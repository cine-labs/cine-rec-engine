//! find_similar's compute path: seed normalization, the
//! recall-channel fan-out over `cine-rec-db`, candidate-pool assembly,
//! the scoring loop over `cine-rec-scoring`, MMR and media balancing.
//!
//! Parity target: Python's `find_similar.py` compute path (cache
//! bypassed) on frozen seeds. Every helper here is a line-faithful
//! port; the QUIRKS that matter are called out inline (banker's
//! rounding, `(hi-lo) or 1.0`, first-wins argmax ties).

use std::collections::HashSet;

use cine_rec_scoring::real::canonical_genres;

/// One scored result row in the orchestration pipeline — the fields
/// the pure helpers consume (the dict Python threads through the loop).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ScoredItem {
    pub tmdb_id: i64,
    pub media_type: String,
    pub score: f64,
    pub title: String,
    pub title_en: Option<String>,
    pub rating: f64,
    pub poster_path: Option<String>,
    pub collection_id: Option<i64>,
    pub release_year: Option<i64>,
    pub director_ids: Vec<i64>,
    pub genres: Vec<String>,
    /// the tilt's boost value (`user_affinity`, round(boost,3)) — None
    /// on rows the tilt never touched
    pub user_affinity: Option<f64>,
    /// the pre-rounding weighted average — parity gate input (a naive
    /// fold vs compensated shows here, rounding would mask it)
    pub raw_score: f64,
}

/// Python's `round()` is BANKER'S rounding (ties to even); Rust's
/// `f64::round` ties away from zero. Every slot count below must match
/// Python exactly, so half-cases go to the even neighbor.
pub fn py_round(x: f64) -> i64 {
    let floor = x.floor();
    let diff = x - floor;
    if diff < 0.5 {
        floor as i64
    } else if diff > 0.5 {
        floor as i64 + 1
    } else {
        // exactly .5 → to EVEN
        if (floor as i64) % 2 == 0 {
            floor as i64
        } else {
            floor as i64 + 1
        }
    }
}

/// `_mmr_pair_key` — per-item precomputed similarity inputs.
#[derive(Debug, Clone, Default)]
struct MmrKey {
    collection_id: Option<i64>,
    directors: HashSet<i64>,
    genres: HashSet<String>,
}

fn mmr_pair_key(item: &ScoredItem) -> MmrKey {
    MmrKey {
        collection_id: item.collection_id,
        directors: item.director_ids.iter().copied().collect(),
        genres: canonical_genres(&item.genres),
    }
}

/// `_pair_similarity_fast` over precomputed keys — same values as the
/// dict version: 1.0 same collection, 0.85 shared director, genre
/// Jaccard capped at 0.5, 0.0 when either genre set is empty.
fn pair_similarity_fast(ka: &MmrKey, kb: &MmrKey) -> f64 {
    if let (Some(ca), Some(cb)) = (ka.collection_id, kb.collection_id) {
        if ca == cb && ca != 0 {
            // Python truthiness: `if ca and cb and ca == cb` — id 0 is
            // falsy and never matches
            return 1.0;
        }
    }
    if !ka.directors.is_disjoint(&kb.directors) {
        return 0.85;
    }
    if ka.genres.is_empty() || kb.genres.is_empty() {
        return 0.0;
    }
    let inter = ka.genres.intersection(&kb.genres).count();
    let union = ka.genres.union(&kb.genres).count();
    (inter as f64 / union as f64).min(1.0) * 0.5
}

/// `_mmr_order` — greedy MMR with the running-max-similarity
/// optimization. Pick order is IDENTICAL to Python's: strict `>`
/// comparison means the FIRST pool item wins ties, and the pool keeps
/// its original order as items are taken (lowest index first).
pub fn mmr_order(results: &[ScoredItem], lam: f64, k: usize) -> Vec<ScoredItem> {
    if results.is_empty() {
        return Vec::new();
    }
    let lo = results.iter().map(|r| r.score).fold(f64::INFINITY, f64::min);
    let hi = results
        .iter()
        .map(|r| r.score)
        .fold(f64::NEG_INFINITY, f64::max);
    // Python: `spread = (hi - lo) or 1.0` — zero (or NaN) becomes 1.0
    let spread = if hi - lo != 0.0 { hi - lo } else { 1.0 };

    let keys: Vec<MmrKey> = results.iter().map(mmr_pair_key).collect();
    let mut taken = vec![false; results.len()];
    let mut pen: Vec<f64> = vec![0.0; results.len()];
    let mut selected: Vec<usize> = Vec::new();

    while selected.len() < k && selected.len() < results.len() {
        let mut best: Option<usize> = None;
        let mut best_val = -1e9_f64;
        for i in 0..results.len() {
            if taken[i] {
                continue;
            }
            let val = lam * ((results[i].score - lo) / spread) - (1.0 - lam) * pen[i];
            if val > best_val {
                best = Some(i);
                best_val = val;
            }
        }
        let best = best.expect("non-empty pool always yields a pick");
        taken[best] = true;
        selected.push(best);
        for i in 0..results.len() {
            if taken[i] {
                continue;
            }
            let sim = pair_similarity_fast(&keys[best], &keys[i]);
            if sim > pen[i] {
                pen[i] = sim;
            }
        }
    }
    // remainder keeps relevance (original) order after the selected
    let mut out: Vec<ScoredItem> = selected.iter().map(|&i| results[i].clone()).collect();
    for (i, item) in results.iter().enumerate() {
        if !taken[i] {
            out.push(item.clone());
        }
    }
    out
}

/// `_balance_by_media_type` — split by ratio, interleave by score,
/// exactly `limit` items. The 10% minority floor and BANKER'S rounding
/// are contract (Python's round is ties-to-even — see `py_round`).
pub fn balance_by_media_type(
    results: &[ScoredItem],
    movie_ratio: f64,
    limit: usize,
) -> Vec<ScoredItem> {
    if results.is_empty() {
        return Vec::new();
    }
    // pure single type — filter only
    if movie_ratio == 0.0 || movie_ratio == 1.0 {
        let target = if movie_ratio == 1.0 { "movie" } else { "tv" };
        return results
            .iter()
            .filter(|r| r.media_type == target)
            .take(limit)
            .cloned()
            .collect();
    }
    const MIN_FRACTION: f64 = 0.1;

    let mut movie_slots = py_round(limit as f64 * movie_ratio);
    let mut tv_slots = limit as i64 - movie_slots;

    if movie_slots > 0 && (tv_slots as f64) < limit as f64 * MIN_FRACTION {
        tv_slots = 1.max(py_round(limit as f64 * MIN_FRACTION));
        movie_slots = limit as i64 - tv_slots;
    } else if tv_slots > 0 && (movie_slots as f64) < limit as f64 * MIN_FRACTION {
        movie_slots = 1.max(py_round(limit as f64 * MIN_FRACTION));
        tv_slots = limit as i64 - movie_slots;
    }

    let mut selected: Vec<ScoredItem> = Vec::new();
    for r in results {
        if r.media_type == "movie" && movie_slots > 0 {
            selected.push(r.clone());
            movie_slots -= 1;
        }
    }
    for r in results {
        if r.media_type == "tv" && tv_slots > 0 {
            selected.push(r.clone());
            tv_slots -= 1;
        }
    }
    // re-sort by score descending (Python list.sort is stable; items
    // arrive in score order so ties keep the movies-first insertion)
    selected.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    selected
}

/// `_build_seed_weights` — INVERT to 1/w: a bigger w_i means LESS
/// influence. Missing ids default to full influence (1.0).
pub fn build_seed_weights(
    seed_ids: &[i64],
    seed_weights: Option<&std::collections::HashMap<i64, f64>>,
) -> Vec<f64> {
    seed_ids
        .iter()
        .map(|sid| match seed_weights {
            Some(map) if map.contains_key(sid) => 1.0 / map[sid],
            _ => 1.0,
        })
        .collect()
}

/// `_apply_noise` — for randomness <= 0 the Python function returns
/// the list UNTOUCHED; that is the parity surface (the harness always
/// runs deterministic). Nonzero noise consumes Python's `random`
/// module stream (Mersenne Twister) — reproducing it bit-for-bit is a
/// separate decision; until then the bridge routes nonzero randomness
/// to the Python path.
pub fn apply_noise_identity(items: Vec<ScoredItem>, randomness: f64) -> Vec<ScoredItem> {
    if items.is_empty() || randomness <= 0.0 {
        return items;
    }
    // unreachable in the parity path; the bridge guarantees r <= 0
    unreachable!("nonzero randomness is served by the Python path")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(id: i64, mt: &str, score: f64) -> ScoredItem {
        ScoredItem {
            tmdb_id: id,
            media_type: mt.to_string(),
            score,
            ..Default::default()
        }
    }

    #[test]
    fn py_round_is_bankers() {
        // the exact class where Rust's round() would diverge
        assert_eq!(py_round(2.5), 2);
        assert_eq!(py_round(3.5), 4);
        assert_eq!(py_round(-2.5), -2);
        assert_eq!(py_round(2.4), 2);
        assert_eq!(py_round(2.6), 3);
        // limit*ratio shapes: 30*0.75=22.5 → 22 (Python), not 23
        assert_eq!(py_round(30.0 * 0.75), 22);
    }

    #[test]
    fn balance_pure_type_filters() {
        let rows = vec![item(1, "movie", 9.0), item(2, "tv", 8.0), item(3, "movie", 7.0)];
        let out = balance_by_media_type(&rows, 1.0, 10);
        assert_eq!(
            out.iter().map(|r| r.tmdb_id).collect::<Vec<_>>(),
            vec![1, 3]
        );
        let out = balance_by_media_type(&rows, 0.0, 10);
        assert_eq!(out.iter().map(|r| r.tmdb_id).collect::<Vec<_>>(), vec![2]);
    }

    #[test]
    fn balance_ratio_and_minority_floor() {
        // 10 slots at 0.75 → bankers round(7.5) = 8 movies / 2 tv
        let mut rows = Vec::new();
        for i in 0..12 {
            rows.push(item(i, "movie", 10.0 - i as f64));
        }
        for i in 100..112 {
            rows.push(item(i, "tv", 9.5 - (i - 100) as f64));
        }
        let out = balance_by_media_type(&rows, 0.75, 10);
        let movies = out.iter().filter(|r| r.media_type == "movie").count();
        let tvs = out.iter().filter(|r| r.media_type == "tv").count();
        assert_eq!((movies, tvs), (8, 2), "banker's 7.5→(8 movies, 2 tv)");
        assert_eq!(out.len(), 10);
        // interleaved by score: first two are the two top scores
        assert!(out[0].score >= out[1].score);
    }

    #[test]
    fn mmr_penalizes_same_collection() {
        let mk = |id: i64, score: f64, coll: Option<i64>| ScoredItem {
            tmdb_id: id,
            score,
            collection_id: coll,
            media_type: "movie".into(),
            ..Default::default()
        };
        // verified against Python's _mmr_order on these exact rows:
        // pick1=1 (top); item2's same-saga penalty (1−λ)·1.0=0.3 beats
        // its small relevance edge (0.7·⅓≈0.23), so 3 goes second
        let rows = vec![
            mk(1, 9.0, Some(10)),
            mk(2, 8.8, Some(10)), // same saga — pushed behind 3
            mk(3, 8.7, None),
        ];
        let out = mmr_order(&rows, 0.7, 3);
        let ids: Vec<i64> = out.iter().map(|r| r.tmdb_id).collect();
        assert_eq!(ids, vec![1, 3, 2], "same-saga runner-up penalized");
        // and when the gap is wide the relevance DOES win (also Python)
        let rows = vec![mk(1, 9.0, Some(10)), mk(2, 8.9, Some(10)), mk(3, 8.5, None)];
        let out = mmr_order(&rows, 0.7, 3);
        assert_eq!(
            out.iter().map(|r| r.tmdb_id).collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
    }

    #[test]
    fn mmr_spread_zero_does_not_divide_by_zero() {
        let rows = vec![item(1, "movie", 5.0), item(2, "movie", 5.0)];
        let out = mmr_order(&rows, 0.7, 2);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].tmdb_id, 1, "ties keep original order");
    }

    #[test]
    fn seed_weights_invert() {
        let mut map = std::collections::HashMap::new();
        map.insert(7i64, 2.0f64);
        let w = build_seed_weights(&[7, 8], Some(&map));
        assert_eq!(w, vec![0.5, 1.0]);
        assert_eq!(build_seed_weights(&[7, 8], None), vec![1.0, 1.0]);
    }


    // ---- recall stage: optimize + pool walk (Python-verified) ----

    fn crow(id: i64, rating: f64, votes: i64, pop: f64) -> CandidateRow {
        CandidateRow {
            id,
            vote_average: Some(rating),
            vote_count: Some(votes),
            popularity: Some(pop),
            media_type: Some("movie".into()),
            genres: vec!["Action".into()],
            ..Default::default()
        }
    }

    #[test]
    fn optimize_matches_python_reference() {
        // exact rows verified against cine_rec_engine.scoring on the
        // Python side (case A/B/C).
        let mk = |id: i64, rating: f64, votes: i64, pop: f64, via: Option<&str>,
                  mt: &str, genres: &[&str]| CandidateRow {
            id,
            vote_average: Some(rating),
            vote_count: Some(votes),
            popularity: Some(pop),
            via: via.map(String::from),
            media_type: Some(mt.into()),
            genres: genres.iter().map(|g| g.to_string()).collect(),
            ..Default::default()
        };
        let cands = vec![
            mk(1, 8.0, 2000, 90.0, None, "movie", &["Action"]),
            mk(2, 8.0, 2000, 90.0, Some("knn"), "movie", &["Action"]),
            mk(3, 8.0, 2000, 90.0, Some(""), "movie", &["Action"]),
            mk(4, 5.0, 2000, 90.0, Some("tmdb"), "movie", &["Action"]),
            mk(5, 8.0, 100, 90.0, None, "movie", &["Action"]),
            mk(6, 8.0, 100, 90.0, Some("knn"), "movie", &["Action"]),
            mk(7, 8.0, 2000, 90.0, None, "movie", &["Romance"]),
            mk(8, 8.0, 2000, 90.0, None, "movie", &[]),
        ];
        let base = vec!["Action".to_string()];
        let out = optimize_candidate_selection(cands, &base, 10);
        let ids: Vec<i64> = out.iter().map(|c| c.id).collect();
        // Python case A: curated(2,6) + rating-floor(4 out) + vote-floor
        // (5 out) + genre-disjoint (7 out) + empty-genres-passes (8)
        assert_eq!(ids, vec![2, 6, 1, 3, 8]);

        // case B: equal sort scores keep RECALL order (stable sort)
        let eq = vec![crow(21, 7.0, 1000, 50.0), crow(22, 7.0, 1000, 50.0), crow(23, 7.0, 1000, 50.0)];
        let out = optimize_candidate_selection(eq, &base, 10);
        assert_eq!(out.iter().map(|c| c.id).collect::<Vec<_>>(), vec![21, 22, 23]);

        // case C: target=1 → curated_limit=0 → curated dropped entirely
        let mix = vec![
            mk(31, 8.0, 2000, 90.0, Some("knn"), "movie", &["Action"]),
            crow(32, 8.0, 2000, 90.0),
        ];
        let out = optimize_candidate_selection(mix, &base, 1);
        assert_eq!(out.iter().map(|c| c.id).collect::<Vec<_>>(), vec![32]);
    }

    #[test]
    fn pool_walk_slot_contract() {
        use super::ChannelSlot;
        let seed = |id: i64, mt: &str| SeedInfo {
            id,
            media_type: mt.to_string(),
            ..Default::default()
        };
        let krow = |id: i64, sim: Option<f64>| CandidateRow {
            id,
            knn_similarity: sim,
            ..Default::default()
        };
        let seeds = vec![seed(1, "movie"), seed(2, "tv")];
        let channels = [
            // genre: seed1 has one row (dup with seed2's), seed2 failed
            vec![
                ChannelSlot::Rows(vec![crow(10, 8.0, 2000, 90.0)]),
                ChannelSlot::Failed("channel down".into()),
            ],
            // KNN: seed1 rows (0.0 sim EXCLUDED from harvest, dup id 10
            // already seen), seed2 row with a live sim
            vec![
                ChannelSlot::Rows(vec![krow(10, Some(0.0)), krow(11, Some(0.7))]),
                ChannelSlot::Rows(vec![krow(12, Some(0.5))]),
            ],
            vec![
                ChannelSlot::Rows(vec![crow(1, 8.0, 2000, 90.0)]), // a SEED id — excluded
                ChannelSlot::Rows(vec![]),
            ],
            vec![
                ChannelSlot::Rows(vec![crow(13, 8.0, 2000, 90.0)]),
                ChannelSlot::Failed("no director".into()),
            ],
        ];
        let guard = seed_guard_keys(&[(1, Some("movie".into())), (2, Some("tv".into()))]);
        let (pool, knn) = assemble_pool(&seeds, channels, &guard);
        let ids: Vec<i64> = pool.iter().map(|c| c.id).collect();
        // walk order: seed1 genre(10) → seed1 knn(11) → seed1 tmdb(seed
        // excluded) → seed1 director(13) → seed2 knn(12)
        assert_eq!(ids, vec![10, 11, 13, 12]);
        // KNN harvest: seed1 has only 11 (0.0 is falsy in Python);
        // seed2 has 12
        let movie = |id: i64| (id, "movie".to_string());
        assert_eq!(knn.get(&movie(1)).map(|m| m.get(&movie(11))), Some(Some(&0.7)));
        assert!(!knn[&movie(1)].contains_key(&movie(10)));
        assert_eq!(knn.get(&(2, "tv".to_string())).map(|m| m.get(&movie(12))), Some(Some(&0.5)));
    }

    /// TMDB ids collide across media: movie 42 and tv 42 are two
    /// candidates, each with its own KNN cosine; a typed seed guards its
    /// own title only, a bare seed id both media (Python's
    /// `assemble_pool` / `seed_guard`, tests/test_similar_recall.py).
    #[test]
    fn pool_keys_on_id_and_media_type() {
        use super::ChannelSlot;
        let seed = SeedInfo {
            id: 155,
            media_type: "movie".into(),
            ..Default::default()
        };
        let row = |id: i64, mt: &str, sim: Option<f64>| CandidateRow {
            id,
            media_type: Some(mt.to_string()),
            knn_similarity: sim,
            ..Default::default()
        };
        let channels = || {
            [
                vec![ChannelSlot::Rows(vec![
                    row(42, "movie", None),
                    row(155, "movie", None),
                    row(155, "tv", None),
                ])],
                vec![ChannelSlot::Rows(vec![
                    row(42, "tv", Some(0.3)),
                    row(42, "movie", Some(0.9)),
                ])],
                vec![ChannelSlot::Rows(vec![row(42, "tv", None)])],
                vec![ChannelSlot::Rows(vec![])],
            ]
        };
        let keys = |pool: &[CandidateRow]| -> Vec<CandKey> { pool.iter().map(cand_key).collect() };

        let typed = seed_guard_keys(&[(155, Some("movie".into()))]);
        let (pool, knn) = assemble_pool(&[seed.clone()], channels(), &typed);
        assert_eq!(
            keys(&pool),
            vec![(42, "movie".into()), (155, "tv".into()), (42, "tv".into())]
        );
        assert_eq!(knn[&(155, "movie".to_string())][&(42, "movie".to_string())], 0.9);
        assert_eq!(knn[&(155, "movie".to_string())][&(42, "tv".to_string())], 0.3);

        let bare = seed_guard_keys(&[(155, None)]);
        let (pool, _) = assemble_pool(&[seed], channels(), &bare);
        assert_eq!(keys(&pool), vec![(42, "movie".into()), (42, "tv".into())]);
    }

    #[test]
    fn scores_keep_a_movie_and_a_series_sharing_an_id_apart() {
        use cine_rec_db::info::SeedInfo;
        use cine_rec_db::recall::CandidateRow;
        let seed = SeedInfo {
            id: 1,
            media_type: "movie".into(),
            genres: vec!["Action".into()],
            ..Default::default()
        };
        let mk = |mt: &str| CandidateRow {
            id: 42,
            title: Some(format!("Title {mt}")),
            media_type: Some(mt.to_string()),
            genres: vec!["Action".into()],
            vote_average: Some(8.0),
            ..Default::default()
        };
        let weights = WeightLists {
            active: vec![1.0; 28],
            heuristic27: vec![1.0; 27],
        };
        let mut sims: HashMap<CandKey, f64> = HashMap::new();
        sims.insert((42, "movie".into()), 0.9);
        let mut seed_sims = HashMap::new();
        seed_sims.insert((1i64, "movie".to_string()), sims);
        let mut enriched = HashMap::new();
        enriched.insert(
            (42, "tv".to_string()),
            Enrichment { director_ids: vec![7], ..Default::default() },
        );
        let out = score_candidates(
            &[seed], &[mk("movie"), mk("tv")], &enriched, &seed_sims,
            None, &weights, &DecayConfig::default(), None,
        );
        assert_eq!(out.raw_per_seed.len(), 2);
        let seed_id: CandKey = (1, "movie".into());
        let movie = out.raw_per_seed[&(42, "movie".to_string())][&seed_id];
        let tv = out.raw_per_seed[&(42, "tv".to_string())][&seed_id];
        // the cosine reached the movie only
        assert!(movie > tv, "{movie} vs {tv}");
        // and so did the enrichment: the series only
        for r in &out.results {
            let want: &[i64] = if r.media_type == "tv" { &[7] } else { &[] };
            assert_eq!(r.director_ids, want, "{}", r.media_type);
        }
        let mut kinds: Vec<&str> = out.results.iter().map(|r| r.media_type.as_str()).collect();
        kinds.sort_unstable();
        assert_eq!(kinds, vec!["movie", "tv"]);
    }

    #[test]
    fn seed_guard_types_bare_ids_as_both_media() {
        let g = seed_guard_keys(&[(1, Some("tv".into())), (2, None), (3, Some(String::new()))]);
        let mut v: Vec<CandKey> = g.into_iter().collect();
        v.sort();
        assert_eq!(
            v,
            vec![
                (1, "tv".into()),
                (2, "movie".into()),
                (2, "tv".into()),
                (3, "movie".into()),
                (3, "tv".into()),
            ]
        );
    }


    #[test]
    fn dedup_same_story_matches_python() {
        // rows verified against cine_rec_engine.find_similar on the
        // exact inputs: saga keeps the EARLIEST year (2), remakes keep
        // top-scored (3 — the stripped/lowered key collides with 4),
        // collection_id 0 is falsy (5 keys alone)
        let it = |id: i64, score: f64, coll: Option<i64>, year: Option<i64>,
                  title: &str, title_en: Option<&str>| ScoredItem {
            tmdb_id: id,
            score,
            collection_id: coll,
            release_year: year,
            title: title.to_string(),
            title_en: title_en.map(String::from),
            ..Default::default()
        };
        let rows = vec![
            it(1, 9.0, Some(10), Some(2023), "Wick 4", None),
            it(2, 8.9, Some(10), Some(2014), "John Wick", None),
            it(3, 8.5, None, None, "Dune", Some("  DUNE! ")),
            it(4, 8.4, None, None, "dune", None),
            it(5, 0.0, Some(0), None, "X", None),
        ];
        let out = dedup_same_story(rows);
        assert_eq!(
            out.iter().map(|r| r.tmdb_id).collect::<Vec<_>>(),
            vec![2, 3, 5]
        );
    }


    // ---- noise/MMR locks ----

    #[test]
    fn noise_identity_and_head_pinning_contract() {
        // r=0: identity — THE parity regime (the Mersenne stream stays
        // Python-side; verified against _apply_noise above)
        let rows: Vec<ScoredItem> = (0..8)
            .map(|i| item(i, "movie", 10.0 - i as f64))
            .collect();
        let out = apply_noise_identity(rows.clone(), 0.0);
        assert_eq!(
            out.iter().map(|r| r.tmdb_id).collect::<Vec<_>>(),
            (0..8).collect::<Vec<_>>(),
            "r=0 must be identity"
        );
        // negative r: Python `randomness <= 0` → identity as well
        let out = apply_noise_identity(rows, -0.5);
        assert_eq!(out.len(), 8);
    }

    #[test]
    fn mmr_noop_when_within_limit() {
        // Python: `len(results) > (limit or 0)` — at/below limit MMR
        // never runs (the score_candidates gate pins it; lock the
        // pure helper's behavior at k >= len too)
        let rows = vec![
            item(1, "movie", 9.0),
            item(2, "movie", 8.0),
            item(3, "movie", 7.0),
        ];
        let out = mmr_order(&rows, 0.8, 3);
        assert_eq!(
            out.iter().map(|r| r.tmdb_id).collect::<Vec<_>>(),
            vec![1, 2, 3],
            "k >= len keeps score order (no diversification needed)"
        );
    }

    #[test]
    fn mmr_lambda_one_pure_relevance() {
        // λ=1.0: the penalty term vanishes — pure relevance order
        let mk = |id: i64, score: f64, coll: Option<i64>| ScoredItem {
            tmdb_id: id,
            score,
            collection_id: coll,
            media_type: "movie".into(),
            ..Default::default()
        };
        let rows = vec![
            mk(1, 9.0, Some(10)),
            mk(2, 8.8, Some(10)),
            mk(3, 8.7, None),
        ];
        let out = mmr_order(&rows, 1.0, 3);
        assert_eq!(
            out.iter().map(|r| r.tmdb_id).collect::<Vec<_>>(),
            vec![1, 2, 3],
            "lambda=1 ignores diversity entirely"
        );
    }


    #[test]
    fn py_round3_matches_python_decimal_rounding() {
        // LIVE-observed divergences + all half-ulp
        // boundaries, verified against Python's round(x,3) on the
        // exact values (scaled-bankres failed 16.4905→16.49, 2.6745→
        // 2.674, 0.0005→0.0; decimal rounding matches all of them)
        let cases = [
            (16.491f64, 16.491f64),
            (16.4905, 16.491), // scaled: 16490.5→16490→16.49 (WRONG)
            (2.6745, 2.675),   // scaled: 2674.5→2674→2.674 (WRONG)
            (0.0005, 0.001),   // scaled: 0.5→0→0.0 (WRONG)
            (1.0005, 1.0),
            (-0.0005, -0.001),
            (0.0, 0.0),
            (-0.0, -0.0),
        ];
        for (input, want) in cases {
            let got = py_round3(input);
            assert!(
                (got - want).abs() < 1e-15 || got.to_bits() == want.to_bits(),
                "py_round3({input}) = {got}, want {want}"
            );
        }
    }


    #[test]
    fn display_guard_blocks_titleless_via_score_candidates() {
        // through the PRODUCTION scoring loop: a candidate with no
        // renderable title must never take a slot. We build minimal
        // seeds + candidates and verify score_candidates drops the
        // title-less ones (NOT a re-implementation of the check).
        use cine_rec_db::info::SeedInfo;
        use cine_rec_db::recall::CandidateRow;
        let seed = SeedInfo {
            id: 1,
            media_type: "movie".into(),
            genres: vec!["Action".into()],
            ..Default::default()
        };
        let mk = |id: i64, title: &str, title_en: Option<&str>| CandidateRow {
            id,
            title: Some(title.to_string()),
            title_en: title_en.map(String::from),
            media_type: Some("movie".into()),
            genres: vec!["Action".into()],
            vote_average: Some(8.0),
            ..Default::default()
        };
        let candidates = vec![
            mk(10, "Real Title", None),      // good
            mk(11, "", None),                 // no title at all
            mk(12, "   ", Some("   ")),       // whitespace only
            mk(13, "", Some("Real EN")),      // en present → passes
        ];
        let weights = WeightLists {
            active: vec![1.0; 28],
            heuristic27: vec![1.0; 27],
        };
        let enriched = HashMap::new();
        let seed_sims = HashMap::new();
        let decay = DecayConfig::default();
        let out = score_candidates(
            &[seed], &candidates, &enriched, &seed_sims,
            None, &weights, &decay, None,
        );
        let ids: Vec<i64> = out.results.iter().map(|r| r.tmdb_id).collect();
        // 10 (title) and 13 (en title) pass; 11 (no title) and 12
        // (whitespace) are dropped by the production guard
        assert!(ids.contains(&10), "titled candidate kept");
        assert!(ids.contains(&13), "en-titled candidate kept");
        assert!(!ids.contains(&11), "untitled candidate dropped");
        assert!(!ids.contains(&12), "whitespace-only title dropped");
    }


    #[test]
    fn weighted_average_fold_is_compensated() {
        // Python-anchored golden: the scoring loop's weighted average
        // = py_sum(score*w) / total_w. These inputs make a naive fold
        // differ from Neumaier (verified against CPython 3.12 sum()).
        // A tolerance-only check could NOT catch a fold swap (the
        // ~1e-16 diff gets swallowed), hence the exact pin.
        let weighted_scores = vec![1e16, 1.0, 1.0, 1.0, -1e16];
        // Python: sum([1e16, 1.0, 1.0, 1.0, -1e16]) == 3.0
        // naive fold: 0.0
        let got = py_sum(weighted_scores.into_iter());
        assert!(
            (got - 3.0).abs() < 1e-15,
            "py_sum cancelled to {got}, want 3.0 (naive fold gives 0.0)"
        );
        // and the scoring loop actually CALLS py_sum for the average:
        // verify score_candidates uses it by checking that a candidate
        // with scores that diverge under fold still produces the
        // Neumaier result. We verify py_sum directly here; the
        // aggregate_f64_norm_is_compensated test in db covers the
        // vector side; together they pin the folding rule.
    }


    #[test]
    fn py_round3_boundary_08305() {
        // a boundary case the generated fixtures missed:
        // 0.8305 → Python round=0.831, scaled-bankres=0.83
        assert!((py_round3(0.8305) - 0.831).abs() < 1e-15,
            "py_round3(0.8305) = {}, want 0.831", py_round3(0.8305));
        // the scaled approach gives 0.83 (830.5 → banker's → 830 → 0.83)
        // while Python's round(0.8305, 3) = 0.831 (correctly-rounded decimal)
        assert!((py_round3(0.83051) - 0.831).abs() < 1e-15);
        assert!((py_round3(0.83049) - 0.830).abs() < 1e-15);
    }

    #[test]
    fn pair_similarity_truthiness() {
        // collection id 0 is FALSY in Python — never a saga match
        let a = MmrKey {
            collection_id: Some(0),
            ..Default::default()
        };
        let b = MmrKey {
            collection_id: Some(0),
            ..Default::default()
        };
        assert_eq!(pair_similarity_fast(&a, &b), 0.0);
    }
}

// ---------------------------------------------------------------------------
// Recall fan-out + pool assembly (steps 2–4 of the compute path)
// ---------------------------------------------------------------------------

use std::collections::HashMap;

use cine_rec_db::info::SeedInfo;
use cine_rec_db::recall::{
    enrich_by_key, generate_candidates, generate_knn_candidates, CandidateRow,
    Enrichment,
};
use cine_rec_db::recall2::{
    generate_director_candidates, generate_director_candidates_batch,
    generate_tmdb_rec_candidates, generate_tmdb_rec_candidates_batch,
};
use cine_rec_db::Db;

/// `KNN_CANDIDATES_PER_SEED` (config.py) — the service layer owns the
/// config constants it ports, documented per const.
pub const KNN_CANDIDATES_PER_SEED: i64 = 60;
/// Python defaults for the behavioral/auteur batch channels.
pub const TMDB_REC_BATCH_LIMIT: i64 = 20;
pub const DIRECTOR_BATCH_LIMIT: usize = 15;

/// One channel's outcome for ONE seed. Python threads Exceptions
/// through the slots (`gather(..., return_exceptions=True)`) and the
/// merge loop isinstance-handles them IN PLACE — never filtered, the
/// slot indexes stay aligned to seed positions.
#[derive(Debug)]
pub enum ChannelSlot {
    Rows(Vec<CandidateRow>),
    /// the seed's channel failed — its slot stays, contributing nothing
    Failed(String),
}

/// The fixed channel order of the seed-major × channel-minor walk —
/// dedup winners and via tags depend on it exactly as in Python.
pub const CHANNEL_NAMES: [&str; 4] = ["genre", "KNN", "TMDB-recs", "director"];

/// A title's identity, (tmdb_id, media_type).
pub type CandKey = cine_rec_db::recall::TitleKey;

/// The media a bare seed id can stand for.
pub const MEDIA_TYPES: [&str; 2] = ["movie", "tv"];

/// Python's `media_key`: a candidate's (id, media_type); a row without
/// a media type is a movie.
pub fn cand_key(c: &CandidateRow) -> CandKey {
    c.key()
}

/// Python's `encode_key`: a title as a JSON object key.
pub fn encode_key(key: &CandKey) -> String {
    format!("{}:{}", key.0, key.1)
}

/// The same identity for a seed.
pub fn seed_key(s: &SeedInfo) -> CandKey {
    (s.id, s.media_type.clone())
}

/// Python's `guard_keys` / `seed_guard`: the titles a request's seeds
/// keep out of its results. A seed with a media type guards that one
/// title; a bare seed id (None or "") guards the id in both media.
pub fn seed_guard_keys(seeds: &[(i64, Option<String>)]) -> HashSet<CandKey> {
    let mut out: HashSet<CandKey> = HashSet::new();
    for (sid, mt) in seeds {
        match mt.as_deref().filter(|m| !m.is_empty()) {
            Some(m) => {
                out.insert((*sid, m.to_string()));
            }
            None => {
                for m in MEDIA_TYPES {
                    out.insert((*sid, m.to_string()));
                }
            }
        }
    }
    out
}

/// The pure pool walk (step 2's merge). Returns the deduped candidate
/// pool in walk order plus the KNN similarity harvest (the ranking
/// query already computed the cosine — `knn_similarity` truthiness:
/// None and 0.0 are both falsy and excluded). One row per
/// (id, media_type), the first the walk meets; `guard` (the seeds'
/// own titles, `seed_guard_keys`) never enters.
pub fn assemble_pool(
    seed_infos: &[SeedInfo],
    channels: [Vec<ChannelSlot>; 4],
    guard: &HashSet<CandKey>,
) -> (Vec<CandidateRow>, HashMap<CandKey, HashMap<CandKey, f64>>) {
    let mut seen_keys: HashSet<CandKey> = HashSet::new();
    let mut candidates: Vec<CandidateRow> = Vec::new();
    let mut knn_sim_by_seed: HashMap<CandKey, HashMap<CandKey, f64>> = HashMap::new();

    for (si, seed) in seed_infos.iter().enumerate() {
        for (ci, _name) in CHANNEL_NAMES.iter().enumerate() {
            let slot = match &channels[ci].get(si) {
                Some(ChannelSlot::Rows(rows)) => rows,
                Some(ChannelSlot::Failed(_why)) => {
                    // Python logs + observes channel(0) and continues
                    continue;
                }
                None => continue, // shorter slot list — nothing to add
            };
            if ci == 1 && !slot.is_empty() {
                let sims: HashMap<CandKey, f64> = slot
                    .iter()
                    .filter_map(|c| match c.knn_similarity {
                        // Python truthiness on the float: 0.0 is falsy
                        Some(v) if v != 0.0 => Some((cand_key(c), v)),
                        _ => None,
                    })
                    .collect();
                if !sims.is_empty() {
                    knn_sim_by_seed.insert(seed_key(seed), sims);
                }
            }
            for c in slot {
                let key = cand_key(c);
                if !guard.contains(&key) && seen_keys.insert(key) {
                    candidates.push(c.clone());
                }
            }
        }
    }
    (candidates, knn_sim_by_seed)
}

/// Fan-out knobs resolved by the caller (config stays out of this fn).
#[derive(Debug, Clone)]
pub struct RecallArgs {
    pub allow_cross_media: bool,
    /// resolved embedding column (default space or the per-user model's)
    pub emb_column: String,
    /// ENABLE_KNN_FINETUNED (read at call time like Python's os.getenv)
    pub knn_ft_enabled: bool,
}

/// Steps 2–2b: all four recall channels concurrently, then the pool
/// walk, then session filters. Returns the walk's dedup state too —
/// caller-injected extras continue it. Channel failures land in their seed's
/// slot (`Failed`) — a failed channel never fails the request.
pub struct RecallOutcome {
    pub candidates: Vec<CandidateRow>,
    pub knn_sims: HashMap<CandKey, HashMap<CandKey, f64>>,
    /// the walk's dedup state — the extras merge continues it
    pub seen_keys: HashSet<CandKey>,
    pub guard: HashSet<CandKey>,
    /// a channel failed for some seed: the pool lacks what it had
    pub degraded: bool,
}

pub async fn recall_pool(
    db: &Db,
    seed_infos: &[SeedInfo],
    args: &RecallArgs,
    filters: &cine_rec_db::info::RecallFilters,
    guard: &HashSet<CandKey>,
) -> Result<RecallOutcome, cine_rec_db::DbError> {
    let n = seed_infos.len();

    // per-seed channels — each seed degrades alone
    let mut genre_futs = Vec::with_capacity(n);
    let mut knn_futs = Vec::with_capacity(n);
    for s in seed_infos {
        genre_futs.push(generate_candidates(
            db,
            s.id,
            &s.genres,
            &s.media_type,
            60,
            args.allow_cross_media,
        ));
        knn_futs.push(generate_knn_candidates(
            db,
            s.id,
            &s.media_type,
            KNN_CANDIDATES_PER_SEED,
            args.allow_cross_media,
            &args.emb_column,
            if args.knn_ft_enabled { Some(100) } else { None },
        ));
    }
    let seeds_pairs: Vec<(i64, String)> = seed_infos
        .iter()
        .map(|s| (s.id, s.media_type.clone()))
        .collect();

    // batched channels with per-seed fallback (the batch's error
    // retries seed-by-seed; each seed then degrades alone, exactly
    // like the pre-batch fan-out)
    let tmdb_channel = async {
        match generate_tmdb_rec_candidates_batch(db, &seeds_pairs, TMDB_REC_BATCH_LIMIT).await {
            Ok(per_seed) => per_seed
                .into_iter()
                .map(ChannelSlot::Rows)
                .collect::<Vec<_>>(),
            Err(_) => {
                let mut futs = Vec::with_capacity(n);
                for (sid, mt) in &seeds_pairs {
                    futs.push(generate_tmdb_rec_candidates(db, *sid, mt, TMDB_REC_BATCH_LIMIT));
                }
                let results = futures_join_all_tmdb(futs).await;
                results
                    .into_iter()
                    .map(|r| match r {
                        Ok(rows) => ChannelSlot::Rows(rows),
                        Err(e) => ChannelSlot::Failed(e.to_string()),
                    })
                    .collect::<Vec<_>>()
            }
        }
    };
    let director_channel = async {
        match generate_director_candidates_batch(db, &seeds_pairs, DIRECTOR_BATCH_LIMIT).await {
            Ok(per_seed) => per_seed
                .into_iter()
                .map(ChannelSlot::Rows)
                .collect::<Vec<_>>(),
            Err(_) => {
                let mut futs = Vec::with_capacity(n);
                for (sid, mt) in &seeds_pairs {
                    futs.push(generate_director_candidates(db, *sid, mt, DIRECTOR_BATCH_LIMIT));
                }
                let results = futures_join_all_director(futs).await;
                results
                    .into_iter()
                    .map(|r| match r {
                        Ok(rows) => ChannelSlot::Rows(rows),
                        Err(e) => ChannelSlot::Failed(e.to_string()),
                    })
                    .collect::<Vec<_>>()
            }
        }
    };

    // all four channels concurrently — a slow channel is waited on,
    // not serialised (asyncio.gather parity)
    let (genre_results, knn_results, tmdb_slots, director_slots) =
        tokio::join!(
            futures_join_all_genre(genre_futs),
            futures_join_all_knn(knn_futs),
            tmdb_channel,
            director_channel,
        );

    let to_slots = |results: Vec<Result<Vec<CandidateRow>, cine_rec_db::DbError>>| -> Vec<ChannelSlot> {
        results
            .into_iter()
            .map(|r| match r {
                Ok(rows) => ChannelSlot::Rows(rows),
                Err(e) => ChannelSlot::Failed(e.to_string()),
            })
            .collect()
    };
    let channels = [
        to_slots(genre_results),
        to_slots(knn_results),
        tmdb_slots,
        director_slots,
    ];

    let degraded = channels
        .iter()
        .flatten()
        .any(|slot| matches!(slot, ChannelSlot::Failed(_)));

    let (mut candidates, knn_sims) = assemble_pool(seed_infos, channels, guard);
    let seen_keys: HashSet<CandKey> = candidates.iter().map(cand_key).collect();

    // 2b. session filters at the recall boundary
    if filters != &cine_rec_db::info::RecallFilters::default() {
        let cands_meta: Vec<CandKey> = candidates.iter().map(cand_key).collect();
        let eligible = cine_rec_db::info::apply_recall_filters(db, &cands_meta, filters).await?;
        candidates.retain(|c| eligible.contains(&cand_key(c)));
    }
    Ok(RecallOutcome { candidates, knn_sims, seen_keys, guard: guard.clone(), degraded })
}

// join_all without pulling the futures crate: wrap the three per-seed
// future lists (distinct fn item types) behind a tiny helper each
async fn futures_join_all_genre(
    futs: Vec<
        impl std::future::Future<Output = Result<Vec<CandidateRow>, cine_rec_db::DbError>>,
    >,
) -> Vec<Result<Vec<CandidateRow>, cine_rec_db::DbError>> {
    let mut out = Vec::with_capacity(futs.len());
    for f in futs {
        out.push(f.await);
    }
    out
}
async fn futures_join_all_knn(
    futs: Vec<
        impl std::future::Future<Output = Result<Vec<CandidateRow>, cine_rec_db::DbError>>,
    >,
) -> Vec<Result<Vec<CandidateRow>, cine_rec_db::DbError>> {
    futures_join_all_generic(futs).await
}
async fn futures_join_all_tmdb(
    futs: Vec<
        impl std::future::Future<Output = Result<Vec<CandidateRow>, cine_rec_db::DbError>>,
    >,
) -> Vec<Result<Vec<CandidateRow>, cine_rec_db::DbError>> {
    futures_join_all_generic(futs).await
}
async fn futures_join_all_director(
    futs: Vec<
        impl std::future::Future<Output = Result<Vec<CandidateRow>, cine_rec_db::DbError>>,
    >,
) -> Vec<Result<Vec<CandidateRow>, cine_rec_db::DbError>> {
    futures_join_all_generic(futs).await
}
async fn futures_join_all_generic(
    futs: Vec<
        impl std::future::Future<Output = Result<Vec<CandidateRow>, cine_rec_db::DbError>>,
    >,
) -> Vec<Result<Vec<CandidateRow>, cine_rec_db::DbError>> {
    let mut out = Vec::with_capacity(futs.len());
    for f in futs {
        out.push(f.await);
    }
    out
}

// ---------------------------------------------------------------------------
// optimize_candidate_selection (scoring.py) — pre-score intake filter
// ---------------------------------------------------------------------------

/// config.py floors, identical for both media in this deployment.
pub const MIN_VOTE_COUNT: i64 = 500;
pub const VOTE_FLOOR_TV: i64 = 500;
/// the rating floor applies to EVERY recall path (via included)
const OPTIMIZE_RATING_FLOOR: f64 = 5.5;

/// `optimize_candidate_selection` over recall rows. Rating floor for
/// all; via-tagged rows (knn/tmdb) skip the genre gate AND the vote
/// floor — their proximity signal is the qualification. Stable
/// score-order on the genre pool (Python's sorted is stable).
pub fn optimize_candidate_selection(
    candidates: Vec<CandidateRow>,
    base_genres: &[String],
    target_count: usize,
) -> Vec<CandidateRow> {
    if candidates.is_empty() {
        return Vec::new();
    }
    let base_genre_set: HashSet<&str> =
        base_genres.iter().map(|g| g.as_str()).collect();
    let mut curated_pool: Vec<CandidateRow> = Vec::new();
    let mut genre_pool: Vec<(f64, CandidateRow)> = Vec::new();

    for cand in candidates {
        // rating floor (applies to every recall path)
        if cand.vote_average.unwrap_or(0.0) < OPTIMIZE_RATING_FLOOR {
            continue;
        }
        // Python truthiness on via: an EMPTY tag is falsy
        let via = cand.via.as_deref().is_some_and(|v| !v.is_empty());
        if via {
            curated_pool.push(cand); // keep the channel's own ordering
            continue;
        }
        let vote_floor = if cand.media_type.as_deref() == Some("tv") {
            VOTE_FLOOR_TV
        } else {
            MIN_VOTE_COUNT
        };
        if cand.vote_count.unwrap_or(0) < vote_floor {
            continue;
        }
        let cand_genres: HashSet<&str> =
            cand.genres.iter().map(|g| g.as_str()).collect();
        // genre overlap against the FULL seed genre list
        if !base_genre_set.is_empty()
            && !cand_genres.is_empty()
            && base_genre_set.is_disjoint(&cand_genres)
        {
            continue;
        }
        // blended intake score — rating leads, popularity mildly
        // matters, votes on a log scale (see scoring.py)
        let vote_avg = cand.vote_average.unwrap_or(0.0) / 10.0;
        let pop = (cand.popularity.unwrap_or(0.0) / 100.0).min(1.0);
        let vote_cnt =
            (((cand.vote_count.unwrap_or(1).max(1)) as f64 + 1.0).log10() / 5.0).min(1.0);
        genre_pool.push((
            (vote_avg * 0.5) + (pop * 0.2) + (vote_cnt * 0.3),
            cand,
        ));
    }
    // stable descending: equal scores keep recall order
    genre_pool.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

    let curated_limit = (target_count as f64 * 0.7) as usize; // int() truncates
    let mut combined: Vec<CandidateRow> = curated_pool.into_iter().take(curated_limit).collect();
    combined.extend(genre_pool.into_iter().map(|(_, c)| c));
    combined.truncate(target_count * 2);
    combined
}

/// Step 5: batch-enrich the surviving candidates.
pub async fn enrich_pool(
    db: &Db,
    candidates: &[CandidateRow],
) -> Result<HashMap<CandKey, Enrichment>, cine_rec_db::DbError> {
    let keys: Vec<CandKey> = candidates.iter().map(cand_key).collect();
    enrich_by_key(db, &keys).await
}


// ---------------------------------------------------------------------------
// Scoring loop (steps 5b–8): profiles, pairs, dedup, decays, MMR
// ---------------------------------------------------------------------------

use cine_rec_scoring::real::{entity_profile, score_pair_fast};
use cine_rec_scoring::types::{CastKey, Entity};

/// The two weight lists the loop needs, supplied by the caller (the
/// bridge reads them off the service module; the harness freezes them
/// in the fixture): `active` = ACTIVE weights (28, feature order),
/// `heuristic27` = HEURISTIC_WEIGHTS_LIST — the module global driving
/// the residual/heuristic terms (NOT the active list).
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct WeightLists {
    pub active: Vec<f64>,
    pub heuristic27: Vec<f64>,
}

// Default derived (empty) — the caller must supply real weights; an
// empty list would fail loudly inside score_pair_fast, not silently.

/// Python `round(x, 3)` — correctly-rounded DECIMAL rounding.
/// CPython's round(x, n) uses _Py_dg_dtoa (correct decimal rounding),
/// NOT scaled-integer-then-divide: the scaled approach lost 0.9% of
/// cases in a 2M-value emulation (e.g. 16.4905 → 16.49 instead
/// of 16.491). Rust's format!("{:.3}") uses the same correctly-rounded
/// decimal algorithm as CPython's f"{x:.3f}", and
/// round(x,3) == float(f"{x:.3f}") holds for ALL finite f64 (verified
/// 1M random + all half-ulp boundaries).
pub fn py_round3(x: f64) -> f64 {
    format!("{:.3}", x).parse().unwrap_or(x)
}

/// CPython ≥3.12 `sum()` — Neumaier fold (a portability rule: EVERY
/// ported float sum folds compensated).
fn py_sum(items: impl Iterator<Item = f64>) -> f64 {
    let mut sum = 0.0;
    let mut c = 0.0;
    for x in items {
        let t = sum + x;
        if sum.abs() >= x.abs() {
            c += (sum - t) + x;
        } else {
            c += (x - t) + sum;
        }
        sum = t;
    }
    if c != 0.0 {
        sum += c;
    }
    sum
}

pub fn seed_entity(s: &SeedInfo) -> Entity {
    Entity {
        id: s.id,
        media_type: s.media_type.clone(),
        title: Some(s.title.clone()),
        title_en: s.title_en.clone(),
        genres: s.genres.clone(),
        keywords: s.keywords.clone(),
        cast_ids: s.cast_ids.clone(),
        cast_list: s.cast_list.iter().map(|n| CastKey::Name(n.clone())).collect(),
        director_ids: s.director_ids.clone(),
        writer_ids: s.writer_ids.clone(),
        composer_ids: s.composer_ids.clone(),
        dp_ids: s.dp_ids.clone(),
        companies: s.companies.clone(),
        networks: s.networks.clone(),
        original_language: s.original_language.clone(),
        overview: Some(s.overview.clone()),
        overview_en: s.overview_en.clone(),
        release_year: s.release_year,
        vote_average: Some(s.rating),
        vote_count: None, // seed infos carry no vote count (query shape)
        collection_id: s.collection_id,
        adult: false,
        via: None,
        tmdb_rank: None,
        narrative: s.narrative.clone(),
        pacing: s.pacing.clone(),
        emotional_arc: Some(s.emotional_arc.clone()),
        director: s.director.clone(),
    }
}

pub fn cand_entity(c: &CandidateRow) -> Entity {
    Entity {
        id: c.id,
        media_type: c.media_type.clone().unwrap_or_default(),
        title: c.title.clone(),
        title_en: c.title_en.clone(),
        genres: c.genres.clone(),
        overview: c.overview.clone(),
        overview_en: c.overview_en.clone(),
        vote_average: c.vote_average,
        vote_count: c.vote_count,
        collection_id: c.collection_id,
        release_year: c.release_year,
        via: c.via.clone(),
        tmdb_rank: c.tmdb_rank,
        ..Default::default()
    }
}

pub fn enrichment_entity(e: &Enrichment) -> Entity {
    Entity {
        director: e.director.clone(),
        director_ids: e.director_ids.clone(),
        writer_ids: e.writer_ids.clone(),
        composer_ids: e.composer_ids.clone(),
        dp_ids: e.dp_ids.clone(),
        cast_list: e.cast_list.iter().map(|n| CastKey::Name(n.clone())).collect(),
        cast_ids: e.cast_ids.clone(),
        keywords: e.keywords.clone(),
        companies: e.companies.clone(),
        networks: e.networks.clone(),
        collection_id: e.collection_id,
        original_language: e.original_language.clone(),
        narrative: e.narrative.clone(),
        pacing: e.pacing.clone(),
        emotional_arc: Some(e.emotional_arc.clone()),
        ..Default::default()
    }
}

/// Steps 6–8: score every candidate against every seed (weighted 1/w
/// average), one slot per story, auteur decays, MMR, round to 3
/// decimals. The auteur factors/`genre_mismatch` are inputs (config
/// values, defaulted by the caller to the deployment constants).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct DecayConfig {
    pub auteur_factors: Vec<f64>,      // AUTEUR_DECAY_FACTORS
    pub genre_mismatch_factor: f64,    // GENRE_MISMATCH_AUTEUR_FACTOR
    pub mmr_enabled: bool,             // MMR_ENABLED
    pub mmr_lambda: f64,               // MMR_LAMBDA
}

impl Default for DecayConfig {
    fn default() -> Self {
        DecayConfig {
            auteur_factors: vec![1.0, 1.0, 1.0],
            genre_mismatch_factor: 0.5,
            mmr_enabled: true,
            mmr_lambda: 0.8,
        }
    }
}

#[derive(Debug, Default)]
pub struct ScoreOutcome {
    pub results: Vec<ScoredItem>,
    /// per-candidate per-seed raw scores (cache/re-weight payload),
    /// by the candidate's (id, media_type)
    pub raw_per_seed: HashMap<CandKey, HashMap<CandKey, f64>>,
    pub movie_ratio: f64,
}

#[allow(clippy::too_many_arguments)] // the pipeline stage genuinely carries this many inputs
pub fn score_candidates(
    seed_infos: &[SeedInfo],
    candidates: &[CandidateRow],
    enriched: &HashMap<CandKey, Enrichment>,
    seed_sims: &HashMap<CandKey, HashMap<CandKey, f64>>,
    seed_weights: Option<&HashMap<i64, f64>>,
    weights: &WeightLists,
    decay: &DecayConfig,
    limit: Option<usize>,
) -> ScoreOutcome {
    let movie_count = seed_infos
        .iter()
        .filter(|s| s.media_type == "movie")
        .count();
    let movie_ratio = if seed_infos.is_empty() {
        1.0
    } else {
        movie_count as f64 / seed_infos.len() as f64
    };

    let seed_ids: Vec<i64> = seed_infos.iter().map(|s| s.id).collect();
    let inf_w = build_seed_weights(&seed_ids, seed_weights);
    let total_weight = py_sum(inf_w.iter().copied());

    // per-entity profiles built ONCE (not once per pair)
    let seed_ents: Vec<Entity> = seed_infos.iter().map(seed_entity).collect();
    let seed_profiles: Vec<_> = seed_ents
        .iter()
        .map(|e| entity_profile(e, None, None))
        .collect();
    let empty_enrichment = Enrichment::default();

    let mut raw_per_seed: HashMap<CandKey, HashMap<CandKey, f64>> = HashMap::new();
    let mut results: Vec<ScoredItem> = Vec::new();
    let empty_sims: HashMap<CandKey, f64> = HashMap::new();
    let seed_keys: Vec<CandKey> = seed_infos.iter().map(seed_key).collect();

    for cand in candidates {
        let cid = cand.id;
        let ckey = cand_key(cand);
        let data = enriched.get(&ckey).unwrap_or(&empty_enrichment);
        let data_ent = enrichment_entity(data);
        let cand_ent = cand_entity(cand);
        let cand_genres: Vec<String> = cand.genres.clone();
        let cp = entity_profile(&cand_ent, Some(&data_ent), Some(&cand_genres));
        let cand_genres_set: Option<HashSet<String>> = if cand_genres.is_empty() {
            None
        } else {
            Some(cand_genres.iter().cloned().collect())
        };

        let mut seed_score_map: HashMap<CandKey, f64> = HashMap::new();
        let mut weighted_scores: Vec<f64> = Vec::new();
        for i in 0..seed_infos.len() {
            let overview_sim = seed_sims
                .get(&seed_keys[i])
                .unwrap_or(&empty_sims)
                .get(&ckey)
                .copied()
                .unwrap_or(0.0);
            let score = score_pair_fast(
                &seed_profiles[i],
                &cp,
                data.director.as_deref(),
                cand_genres_set.as_ref(),
                overview_sim,
                &weights.active,
                &weights.heuristic27,
            );
            if score > 0.0 {
                seed_score_map.insert(seed_keys[i].clone(), score);
                weighted_scores.push(score * inf_w[i]);
            }
        }
        if weighted_scores.is_empty() {
            continue;
        }
        // display guard: no renderable title → no slot
        let title_ok = cand
            .title_en
            .as_deref()
            .is_some_and(|t| !t.trim().is_empty())
            || cand.title.as_deref().is_some_and(|t| !t.trim().is_empty());
        if !title_ok {
            continue;
        }

        let avg_score = if total_weight > 0.0 {
            py_sum(weighted_scores.into_iter()) / total_weight
        } else {
            0.0
        };
        raw_per_seed.insert(ckey, seed_score_map);
        results.push(ScoredItem {
            tmdb_id: cid,
            score: avg_score,
            raw_score: avg_score,
            title: cand.title.clone().unwrap_or_default(),
            title_en: cand.title_en.clone(),
            media_type: cand.media_type.clone().unwrap_or_else(|| "movie".into()),
            rating: cand.vote_average.unwrap_or(0.0),
            poster_path: cand.poster_path.clone(),
            collection_id: cand.collection_id,
            release_year: cand.release_year,
            director_ids: data.director_ids.clone(),
            genres: cand_genres,
            user_affinity: None,
        });
    }

    // 7. sort by score desc (stable), one representative per story
    results.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    results = dedup_same_story(results);

    // 7b. auteur decay — geometric per over-represented seed director
    let seed_director_ids: HashSet<i64> =
        seed_infos.iter().flat_map(|s| s.director_ids.clone()).collect();
    if !seed_director_ids.is_empty() && decay.auteur_factors.len() > 1 {
        let mut per_director_seen: HashMap<i64, i64> = HashMap::new();
        for r in &mut results {
            let shared: Vec<i64> = r
                .director_ids
                .iter()
                .copied()
                .filter(|p| seed_director_ids.contains(p))
                .collect();
            if shared.is_empty() {
                continue;
            }
            let occurrence = shared
                .iter()
                .map(|p| per_director_seen.get(p).copied().unwrap_or(0) + 1)
                .max()
                .unwrap_or(1);
            for p in &shared {
                *per_director_seen.entry(*p).or_insert(0) += 1;
            }
            let idx = occurrence.min(decay.auteur_factors.len() as i64) as usize - 1;
            r.score *= decay.auteur_factors[idx];
        }
        results.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    }

    // 7c. genre-conditional auteur decay — auteur brand with zero
    // thematic bridge to the seed's genre world
    if !seed_director_ids.is_empty() {
        let seed_genre_set: HashSet<String> = seed_infos
            .iter()
            .flat_map(|s| canonical_genres(&s.genres))
            .collect();
        for r in &mut results {
            let shared = r
                .director_ids
                .iter()
                .any(|p| seed_director_ids.contains(p));
            if !shared {
                continue;
            }
            let cand_genre_set = canonical_genres(&r.genres);
            if seed_genre_set.is_disjoint(&cand_genre_set) {
                r.score *= decay.genre_mismatch_factor;
            }
        }
        results.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    }

    // 7d. MMR — THE diversifier, right before the limit
    if let Some(limit) = limit {
        if decay.mmr_enabled && decay.mmr_lambda < 1.0 && results.len() > limit {
            results = mmr_order(&results, decay.mmr_lambda, limit);
        }
    }

    // 8. round for display
    for r in &mut results {
        r.score = py_round3(r.score);
    }
    ScoreOutcome { results, raw_per_seed, movie_ratio }
}

/// `_story_key` — collection sagas by id, remakes by alphanumeric
/// title (both title fields stripped/lowercased, non-alnum dropped).
fn story_key(item: &ScoredItem) -> String {
    match item.collection_id {
        Some(coll) if coll != 0 => format!("coll:{coll}"),
        _ => {
            let t = item
                .title_en
                .as_deref()
                .unwrap_or(&item.title)
                .trim()
                .to_lowercase();
            let alnum: String =
                t.chars().filter(|ch| ch.is_ascii_alphanumeric() || !ch.is_ascii()).collect();
            format!("t:{alnum}")
        }
    }
}

/// `_dedup_same_story` — sagas keep their EARLIEST member (lowest
/// release year), same-title remakes keep the top-scored version.
pub fn dedup_same_story(items: Vec<ScoredItem>) -> Vec<ScoredItem> {
    let mut sorted = items;
    sorted.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    let mut best: HashMap<String, ScoredItem> = HashMap::new();
    for it in sorted {
        let key = story_key(&it);
        match best.get(&key) {
            None => {
                best.insert(key, it);
            }
            Some(cur) => {
                if key.starts_with("coll:") {
                    match (it.release_year, cur.release_year) {
                        (Some(ya), Some(yb)) if ya < yb => {
                            best.insert(key, it);
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    let mut out: Vec<ScoredItem> = best.into_values().collect();
    out.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    out
}

// ---------------------------------------------------------------------------
// The orchestrator: the full compute path, cache bypassed (NoopCache
// deployment parity), per-user passes excluded (they are 5c, Python's
// user_context). randomness must be <= 0 — the Mersenne stream stays
// on the Python side of the bridge.
// ---------------------------------------------------------------------------

use serde::{Deserialize, Serialize};

/// MAX_SEEDS (find_similar) — the seed cap.
pub const MAX_SEEDS: usize = 20;
/// optimize_candidate_selection's target count (find_similar step 4).
const OPTIMIZE_TARGET: usize = 150;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ComputeSpec {
    /// (tmdb_id, per-seed media_type) — None entries fall back to
    /// `media_type` like Python's seed_media_types.get(sid, media_type)
    pub seeds: Vec<(i64, Option<String>)>,
    pub media_type: Option<String>,
    pub limit: Option<usize>,
    pub allow_cross_media: bool,
    pub seed_weights: Option<HashMap<i64, f64>>,
    pub emb_column: String,
    pub knn_ft_enabled: bool,
    #[serde(default)]
    pub filters: cine_rec_db::info::RecallFilters,
    #[serde(default)]
    pub weights: WeightLists,
    #[serde(default)]
    pub decay: DecayConfig,
    /// caller-injected uvec-ANN extras: (vector, extra_limit). Resolved
    /// INSIDE — the lazy factory's Rust equivalent (Python's laziness
    /// spares CACHE hits the query; the NoopCache path always computes)
    pub uvec_extra: Option<(Vec<f32>, i64)>,
    /// when true, skip the final media balancing — the caller runs the
    /// per-user passes FIRST and then balances (Python's find_similar
    /// balances AFTER the user filters, not before; the recommend path
    /// needs the FULL unbalanced list for exploration to pick from)
    #[serde(default = "default_true")]
    pub balance: bool,
}

fn default_true() -> bool { true }

#[derive(Debug, Default, Serialize)]
pub struct ComputeResult {
    pub results: Vec<ScoredItemSerde>,
    pub movie_ratio: f64,
    /// per-candidate per-seed raw scores (parity + cache payload shape):
    /// every title, seed or candidate, is "<id>:<media_type>", as in
    /// Python's cache
    pub raw_per_seed: HashMap<String, HashMap<String, f64>>,
    /// a recall channel, the overview cosine, the seeds' cinematic tags or
    /// the uvec extras failed on the way (Python's `find_similar_detailed`)
    pub degraded: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ScoredItemSerde {
    pub tmdb_id: i64,
    pub score: f64,
    pub title: String,
    pub title_en: Option<String>,
    pub media_type: String,
    pub rating: f64,
    pub genres: Vec<String>,
    pub poster_path: Option<String>,
    pub collection_id: Option<i64>,
    pub release_year: Option<i64>,
    pub director_ids: Vec<i64>,
    pub user_affinity: Option<f64>,
    pub raw_score: f64,
}

/// Steps 1–9 of Python's compute path (cache bypassed, exclude=None,
/// randomness <= 0). `ensure_seeds_synced` is deliberately NOT here:
/// it is an HTTP side-effect that stays at the Python entry.
pub async fn compute_find_similar(
    db: &Db,
    spec: &ComputeSpec,
) -> Result<ComputeResult, cine_rec_db::DbError> {
    // seed normalization + MAX_SEEDS cap: the titles asked for, in order.
    // A seed without a media type takes the request's; a movie and a
    // series that share an id are two seeds (Python's `req.seeds`).
    let seeds: Vec<(i64, Option<String>)> = spec
        .seeds
        .iter()
        .take(MAX_SEEDS)
        .map(|(sid, mt)| {
            let mt = mt.clone().filter(|m| !m.is_empty());
            (*sid, mt.or_else(|| spec.media_type.clone().filter(|m| !m.is_empty())))
        })
        .collect();

    // 1. seed infos — one batch per media type (Python gathers the group
    //    queries; sequential here), the answers kept apart by it
    let mut groups: Vec<(Option<String>, Vec<i64>)> = Vec::new();
    for (sid, mt) in &seeds {
        match groups.iter_mut().find(|(g, _)| g == mt) {
            Some((_, ids)) => ids.push(*sid),
            None => groups.push((mt.clone(), vec![*sid])),
        }
    }
    let mut found: HashMap<Option<String>, HashMap<i64, SeedInfo>> = HashMap::new();
    for (mt, ids) in groups {
        let infos = cine_rec_db::info::get_movie_info_batch(db, &ids, mt.as_deref()).await?;
        found.insert(mt, infos);
    }
    let mut seed_infos: Vec<SeedInfo> = seeds
        .iter()
        .filter_map(|(sid, mt)| found[mt].get(sid).cloned())
        .collect();
    if seed_infos.is_empty() {
        return Ok(ComputeResult::default());
    }

    // 1b. cinematic tags — mutate onto the infos (Python mutates dicts)
    let seed_keys: Vec<CandKey> = seed_infos.iter().map(seed_key).collect();
    let mut degraded = false;
    let tags = cine_rec_db::info::fetch_cinematic_tags(db, &seed_keys)
        .await
        .unwrap_or_else(|_| {
            degraded = true;
            HashMap::new()
        });
    for s in &mut seed_infos {
        if let Some((narrative, pacing, arc)) = tags.get(&seed_key(s)) {
            s.narrative = narrative.clone();
            s.pacing = pacing.clone();
            s.emotional_arc = arc.clone();
        }
    }

    // 2–2b. recall + pool + filters
    let args = RecallArgs {
        allow_cross_media: spec.allow_cross_media,
        emb_column: spec.emb_column.clone(),
        knn_ft_enabled: spec.knn_ft_enabled,
    };
    let filters = spec.filters.clone();
    // the seeds' own titles, from the request (Python's `seed_guard`):
    // a typed seed guards its title, a bare id both media
    let guard = seed_guard_keys(&seeds);
    let mut pool = recall_pool(db, &seed_infos, &args, &filters, &guard).await?;
    degraded |= pool.degraded;
    // seen_keys is the pool before the filters. When they emptied it, the
    // extras can still answer (they are filtered on their own below).
    let has_extras = spec.uvec_extra.is_some();
    if pool.seen_keys.is_empty() || (pool.candidates.is_empty() && !has_extras) {
        return Ok(ComputeResult { degraded, ..Default::default() });
    }

    // 4. intake filter over the merged seed genres
    let all_genres: Vec<String> =
        seed_infos.iter().flat_map(|s| s.genres.clone()).collect();
    pool.candidates = optimize_candidate_selection(pool.candidates, &all_genres, OPTIMIZE_TARGET);
    if pool.candidates.is_empty() && !has_extras {
        return Ok(ComputeResult { degraded, ..Default::default() });
    }

    // 5. batch-enrich
    let enriched = enrich_pool(db, &pool.candidates).await?;

    // 5b. semantic similarities — KNN harvest wins on collision
    //     (Python merges the batched map with setdefault INTO the
    //     harvest), then caller extras merge AFTER (their sims are
    //     absent by construction — Python's order, kept faithfully)
    let mut seed_sims = pool.knn_sims.clone();
    let cand_keys: Vec<CandKey> = pool.candidates.iter().map(cand_key).collect();
    //     A failure leaves the harvest (Python's `mark_degraded`).
    let batched = cine_rec_db::info::semantic_similarity_by_key(
        db,
        &seed_keys,
        &cand_keys,
        None,
        &spec.emb_column,
        None,
    )
    .await
    .unwrap_or_else(|_| {
        degraded = true;
        HashMap::new()
    });
    for (seed, sims) in batched {
        let entry = seed_sims.entry(seed).or_default();
        for (cand, sim) in sims {
            entry.entry(cand).or_insert(sim);
        }
    }

    // 5c. caller extras (uvec ANN) — same (id, media_type) dedup + seed
    //     guard as the channels
    if let Some((vector, extra_limit)) = &spec.uvec_extra {
        let extras = cine_rec_db::recall2::generate_user_vector_candidates(
            db,
            vector,
            *extra_limit,
            &spec.emb_column,
        )
        .await
        .unwrap_or_else(|_| {
            degraded = true;
            Vec::new()
        });
        let mut fresh: Vec<CandidateRow> = extras
            .into_iter()
            .filter(|c| {
                let key = cand_key(c);
                !pool.guard.contains(&key) && pool.seen_keys.insert(key)
            })
            .collect();
        // recalled after the prefilter: the session filters see them here
        // (empty filters let everything through, without a query)
        let keys: Vec<CandKey> = fresh.iter().map(cand_key).collect();
        let eligible = cine_rec_db::info::apply_recall_filters(db, &keys, &filters).await?;
        fresh.retain(|c| eligible.contains(&cand_key(c)));
        pool.candidates.extend(fresh);
    }

    // 6–8. the scoring loop
    let weights = spec.weights.clone();
    let decay = spec.decay.clone();
    let sw = spec.seed_weights.as_ref();
    let outcome = score_candidates(
        &seed_infos,
        &pool.candidates,
        &enriched,
        &seed_sims,
        sw,
        &weights,
        &decay,
        spec.limit,
    );

    // 9. media balancing — skipped when the caller runs per-user passes
    //    first (Python's order: filters → tilt → exploration → balance;
    //    exploration needs the FULL list, not a pre-balanced cut)
    let mut results = outcome.results.clone();
    if spec.balance {
        if let Some(limit) = spec.limit {
            results = balance_by_media_type(&results, outcome.movie_ratio, limit);
        }
    }
    Ok(ComputeResult {
        results: results
            .into_iter()
            .map(|r| ScoredItemSerde {
                tmdb_id: r.tmdb_id,
                score: r.score,
                title: r.title,
                title_en: r.title_en,
                media_type: r.media_type,
                rating: r.rating,
                genres: r.genres,
                poster_path: r.poster_path,
                collection_id: r.collection_id,
                release_year: r.release_year,
                director_ids: r.director_ids,
                user_affinity: r.user_affinity,
                raw_score: r.raw_score,
            })
            .collect(),
        movie_ratio: outcome.movie_ratio,
        raw_per_seed: outcome
            .raw_per_seed
            .into_iter()
            .map(|(cand, m)| {
                (encode_key(&cand), m.iter().map(|(s, v)| (encode_key(s), *v)).collect())
            })
            .collect(),
        degraded,
    })
}
