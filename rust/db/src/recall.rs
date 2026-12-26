//! Recall channels — the Rust port of `queries.py`: the genre channel,
//! batch enrichment, KNN, and the remaining recall generators the
//! engine's fan-out calls.
//!
//! Faithfulness rules:
//! * SQL text is copied VERBATIM from the Python source (including the
//!   comment banners that explain query-shape decisions — a planner
//!   hint documented only in a comment is part of the behavior).
//! * Every query goes through the `{t_*}` resolver (or builds names
//!   via `SchemaMap::name` where Python did — the KNN arms).
//! * Degrade points mirror the Python excepts exactly: keywords and
//!   cinematic tolerate a missing TABLE; KNN latches off on missing
//!   column/object/table.

use std::collections::HashMap;

use crate::executor::{row, Bind, Db, DbError};

/// A title's identity: TMDB ids collide across media (movie 155 is not
/// tv 155), so a title is keyed by (tmdb_id, media_type).
pub type TitleKey = (i64, String);

/// A recall candidate row — the Python dict shape of
/// `generate_candidates` / KNN rows.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CandidateRow {
    pub id: i64,
    pub title: Option<String>,
    pub title_en: Option<String>,
    pub media_type: Option<String>,
    pub overview: Option<String>,
    pub overview_en: Option<String>,
    pub vote_average: Option<f64>,
    pub vote_count: Option<i64>,
    pub popularity: Option<f64>,
    pub poster_path: Option<String>,
    pub collection_id: Option<i64>,
    pub release_year: Option<i64>,
    pub genres: Vec<String>,
    /// recall channel tag ("knn" for the semantic channel)
    pub via: Option<String>,
    pub knn_similarity: Option<f64>,
    /// TMDB behavioral rank (via="tmdb" rows).
    pub tmdb_rank: Option<i64>,
}

impl CandidateRow {
    /// Python's `media_key`: the row's (id, media_type); a row without a
    /// media type is a movie.
    pub fn key(&self) -> TitleKey {
        let mt = self
            .media_type
            .as_deref()
            .filter(|m| !m.is_empty())
            .unwrap_or("movie");
        (self.id, mt.to_string())
    }

    /// TMDB behavioral rank (`via="tmdb"` rows carry it).
    pub fn tmdb_rank(&self) -> Option<i64> {
        self.tmdb_rank
    }

    pub(crate) fn from_recall_row(r: &sqlx::postgres::PgRow) -> Result<Self, DbError> {
        Ok(Self {
            id: row::opt_i64(r, "id")?.unwrap_or_default(),
            title: row::opt_text(r, "title")?,
            title_en: row::opt_text(r, "title_en")?,
            media_type: row::opt_text(r, "media_type")?,
            overview: row::opt_text(r, "overview")?,
            overview_en: row::opt_text(r, "overview_en")?,
            vote_average: row::opt_f64(r, "vote_average")?,
            vote_count: row::opt_i64(r, "vote_count")?,
            popularity: row::opt_f64(r, "popularity")?,
            poster_path: row::opt_text(r, "poster_path")?,
            collection_id: row::opt_i64(r, "collection_id")?,
            release_year: row::opt_i64(r, "release_year")?,
            genres: row::opt_text_array(r, "genres")?.unwrap_or_default(),
            via: None,
            knn_similarity: row::opt_f64(r, "knn_similarity")?,
            tmdb_rank: row::opt_i64(r, "tmdb_rank")?,
        })
    }
}

/// `generate_candidates` — the genre channel: same media_type and at
/// least one overlapping genre, ordered by popularity then rating.
///
/// `allow_cross_media` keeps a per-medium budget of `limit` (a global
/// order let one medium crowd out the other's classics).
pub async fn generate_candidates(
    db: &Db,
    base_movie_id: i64,
    base_genres: &[String],
    media_type: &str,
    limit: i64,
    allow_cross_media: bool,
) -> Result<Vec<CandidateRow>, DbError> {
    if base_genres.is_empty() {
        return Ok(Vec::new());
    }

    const CROSS_SQL: &str = r#"
                SELECT
                    m.id,
                    m.title,
                    m.title_en,
                    m.media_type,
                    m.overview,
                    m.overview_en,
                    m.vote_average::float,
                    m.vote_count::int,
                    m.popularity::float,
                    m.poster_path,
                    m.collection_id,
                    EXTRACT(YEAR FROM COALESCE(m.release_date, m.first_air_date))::int AS release_year,
                    ARRAY(
                        SELECT g.name
                        FROM {t_tmdb_genres} g
                        JOIN {t_tmdb_media_genres} mg ON g.id = mg.genre_id
                        WHERE (mg.media_id, mg.media_type) = (m.id, m.media_type)
                    ) as genres
                FROM {t_tmdb_media} m
                WHERE m.id != $1
                  AND m.vote_average >= 5.5
                  AND EXISTS (
                      SELECT 1 FROM {t_tmdb_media_genres} mg
                      JOIN {t_tmdb_genres} g ON mg.genre_id = g.id
                      WHERE (mg.media_id, mg.media_type) = (m.id, m.media_type)
                        AND g.name = ANY($2::text[])
                  )
                ORDER BY
                    -- genre-overlap count first (the channel's whole point),
                    -- then a quality blend — raw popularity alone buried
                    -- classics under fresh high-pop titles (#1)
                    (
                        SELECT count(*) FROM {t_tmdb_media_genres} mg
                        JOIN {t_tmdb_genres} g ON mg.genre_id = g.id
                        WHERE (mg.media_id, mg.media_type) = (m.id, m.media_type)
                          AND g.name = ANY($2::text[])
                    ) DESC,
                    (m.vote_count * m.vote_average) DESC,
                    m.popularity DESC
                LIMIT $3 * 2  -- per-medium budget: the dedup below keeps
                              -- `limit` per media_type, so one hot medium
                              -- can no longer starve the other (#1)
                "#;

    const SAME_SQL: &str = r#"
                SELECT
                    m.id,
                    m.title,
                    m.title_en,
                    m.media_type,
                    m.overview,
                    m.overview_en,
                    m.vote_average::float,
                    m.vote_count::int,
                    m.popularity::float,
                    m.poster_path,
                    m.collection_id,
                    EXTRACT(YEAR FROM COALESCE(m.release_date, m.first_air_date))::int AS release_year,
                    ARRAY(
                        SELECT g.name
                        FROM {t_tmdb_genres} g
                        JOIN {t_tmdb_media_genres} mg ON g.id = mg.genre_id
                        WHERE (mg.media_id, mg.media_type) = (m.id, m.media_type)
                    ) as genres
                FROM {t_tmdb_media} m
                WHERE m.media_type = $1
                  AND m.id != $2
                  AND m.vote_average >= 5.5
                  AND EXISTS (
                      SELECT 1 FROM {t_tmdb_media_genres} mg
                      JOIN {t_tmdb_genres} g ON mg.genre_id = g.id
                      WHERE (mg.media_id, mg.media_type) = (m.id, m.media_type)
                        AND g.name = ANY($3::text[])
                  )
                ORDER BY m.popularity DESC, m.vote_average DESC
                LIMIT $4
                "#;

    let rows = if allow_cross_media {
        db.fetch(
            CROSS_SQL,
            &[
                ("id", Bind::I64(base_movie_id)),
                ("genres", Bind::TextArray(base_genres.to_vec())),
                ("limit", Bind::I64(limit)),
            ],
        )
        .await?
    } else {
        db.fetch(
            SAME_SQL,
            &[
                ("media_type", Bind::Text(media_type.to_string())),
                ("id", Bind::I64(base_movie_id)),
                ("genres", Bind::TextArray(base_genres.to_vec())),
                ("limit", Bind::I64(limit)),
            ],
        )
        .await?
    };

    let mut cands: Vec<CandidateRow> = rows
        .iter()
        .map(CandidateRow::from_recall_row)
        .collect::<Result<Vec<_>, _>>()?;

    if allow_cross_media {
        // per-medium budget: rank within each media_type, keep `limit`
        // per side (issue #1 — a UNION ordered globally let one medium
        // crowd out the other's classics)
        let base_set: std::collections::HashSet<&String> = base_genres.iter().collect();
        cands.sort_by(|a, b| {
            let overlap =
                |c: &CandidateRow| c.genres.iter().filter(|g| base_set.contains(g)).count();
            let vc = |c: &CandidateRow| {
                (c.vote_count.unwrap_or(0) as f64) * c.vote_average.unwrap_or(0.0)
            };
            overlap(b)
                .cmp(&overlap(a))
                .then_with(|| {
                    vc(b)
                        .partial_cmp(&vc(a))
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| {
                    b.popularity
                        .partial_cmp(&a.popularity)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
        });
        // Python builds a per-medium `budgeted` list here but never
        // assigns it back — the budget is dead code in production and
        // the full sorted slice (LIMIT 2×limit) is what callers get.
        // Parity replicates the OBSERVED behavior; flagged to the owner.
        let _ = limit;
    }

    // Quality slice: rating-ordered among well-voted titles sharing a
    // genre — mid-tail gems (an 8.5-rated anime with modest popularity)
    // never make the popularity slice but belong in the shortlist.
    let q_rows: Vec<sqlx::postgres::PgRow> = if allow_cross_media {
        db.fetch(
            r#"
                SELECT m.id, m.title, m.title_en, m.media_type, m.overview,
                       m.overview_en, m.vote_average::float, m.vote_count::int,
                       m.popularity::float, m.poster_path, m.collection_id,
                       EXTRACT(YEAR FROM COALESCE(m.release_date, m.first_air_date))::int
                           AS release_year,
                       ARRAY(
                           SELECT g.name FROM {t_tmdb_genres} g
                           JOIN {t_tmdb_media_genres} mg ON g.id = mg.genre_id
                           WHERE (mg.media_id, mg.media_type) = (m.id, m.media_type)
                       ) as genres
                FROM {t_tmdb_media} m
                WHERE m.id != $1 AND m.vote_average >= 7.0 AND m.vote_count >= $4
                  AND EXISTS (
                      SELECT 1 FROM {t_tmdb_media_genres} mg
                      JOIN {t_tmdb_genres} g ON mg.genre_id = g.id
                      WHERE (mg.media_id, mg.media_type) = (m.id, m.media_type) AND g.name = ANY($2::text[])
                  )
                ORDER BY m.vote_average DESC, m.vote_count DESC
                LIMIT $3
                "#,
            &[
                ("id", Bind::I64(base_movie_id)),
                ("genres", Bind::TextArray(base_genres.to_vec())),
                ("slice", Bind::I64(QUALITY_SLICE)),
                ("floor", Bind::I64(500)),
            ],
        )
        .await?
    } else {
        db.fetch(
            r#"
                SELECT m.id, m.title, m.title_en, m.media_type, m.overview,
                       m.overview_en, m.vote_average::float, m.vote_count::int,
                       m.popularity::float, m.poster_path, m.collection_id,
                       EXTRACT(YEAR FROM COALESCE(m.release_date, m.first_air_date))::int
                           AS release_year,
                       ARRAY(
                           SELECT g.name FROM {t_tmdb_genres} g
                           JOIN {t_tmdb_media_genres} mg ON g.id = mg.genre_id
                           WHERE (mg.media_id, mg.media_type) = (m.id, m.media_type) AND mg.media_type = m.media_type
                       ) as genres
                FROM {t_tmdb_media} m
                WHERE m.media_type = $1 AND m.id != $2
                  AND m.vote_average >= 7.0 AND m.vote_count >= $4
                  AND EXISTS (
                      SELECT 1 FROM {t_tmdb_media_genres} mg
                      JOIN {t_tmdb_genres} g ON mg.genre_id = g.id
                      WHERE (mg.media_id, mg.media_type) = (m.id, m.media_type) AND mg.media_type = m.media_type
                        AND g.name = ANY($3::text[])
                  )
                ORDER BY m.vote_average DESC, m.vote_count DESC
                LIMIT $5
                "#,
            &[
                ("media_type", Bind::Text(media_type.to_string())),
                ("id", Bind::I64(base_movie_id)),
                ("genres", Bind::TextArray(base_genres.to_vec())),
                ("floor", Bind::I64(vote_floor_for(Some(media_type)))),
                ("slice", Bind::I64(QUALITY_SLICE)),
            ],
        )
        .await?
    };
    let mut seen: std::collections::HashSet<TitleKey> =
        cands.iter().map(CandidateRow::key).collect();
    for r in &q_rows {
        let c = CandidateRow::from_recall_row(r)?;
        if seen.insert(c.key()) {
            cands.push(c);
        }
    }

    Ok(cands)
}

/// One enrichment bundle — the per-candidate dict shape of
/// `enrich_by_key`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Enrichment {
    pub director: Option<String>,
    pub director_ids: Vec<i64>,
    pub writer_ids: Vec<i64>,
    pub composer_ids: Vec<i64>,
    pub dp_ids: Vec<i64>,
    pub cast_list: Vec<String>,
    pub cast_ids: Vec<i64>,
    pub keywords: Vec<String>,
    pub companies: Vec<String>,
    pub networks: Vec<String>,
    pub collection_id: Option<i64>,
    pub original_language: Option<String>,
    pub narrative: Option<String>,
    pub pacing: Option<String>,
    pub emotional_arc: Vec<String>,
}

/// The two parameters every enrichment statement takes: the ids and,
/// aligned with them, the media types.
fn key_binds(keys: &[TitleKey]) -> [(&'static str, Bind); 2] {
    [
        ("ids", Bind::I64Array(keys.iter().map(|k| k.0).collect())),
        ("mts", Bind::TextArray(keys.iter().map(|k| k.1.clone()).collect())),
    ]
}

/// The (media_id, media_type) a row of those statements is about.
fn row_key(r: &sqlx::postgres::PgRow, id_column: &str) -> Result<TitleKey, DbError> {
    Ok((
        row::opt_i64(r, id_column)?.unwrap_or_default(),
        row::opt_text(r, "media_type")?.unwrap_or_default(),
    ))
}

/// `enrich_by_key` — director/writer/composer/dp/cast/keywords/
/// companies/networks/collection/language/narrative for many titles in
/// batched queries, by (tmdb_id, media_type): a movie and a series that
/// share an id are two entries, each with its own data. Every key asked
/// for is in the answer.
///
/// Degrade: keywords and cinematic tolerate a MISSING TABLE (channel
/// off in place); everything else must exist.
pub async fn enrich_by_key(
    db: &Db,
    keys: &[TitleKey],
) -> Result<HashMap<TitleKey, Enrichment>, DbError> {
    let mut out: HashMap<TitleKey, Enrichment> = keys
        .iter()
        .map(|key| (key.clone(), Enrichment::default()))
        .collect();
    if out.is_empty() {
        return Ok(out);
    }
    let binds = key_binds(keys);

    // Batch: directors — names for display/string-fallback plus the
    // person_id array the scoring layer matches on.
    const DIRECTOR_SQL: &str = r#"
            SELECT c.media_id, c.media_type,
                   MIN(p.name) as director,
                   ARRAY_AGG(c.person_id) as director_ids
            FROM {t_tmdb_crew} c
            JOIN {t_tmdb_people} p ON c.person_id = p.id
            WHERE (c.media_id, c.media_type) IN (
                      SELECT * FROM unnest($1::bigint[], $2::text[])
                  )
              AND c.job IN ('Director', 'Creator')
            GROUP BY c.media_id, c.media_type
            "#;
    for r in db.fetch(DIRECTOR_SQL, &binds).await? {
        let e = out.entry(row_key(&r, "media_id")?).or_default();
        e.director = row::opt_text(&r, "director")?;
        e.director_ids = row::opt_i64_array(&r, "director_ids")?.unwrap_or_default();
    }

    // Batch: writers (person_ids for the writer-DNA match)
    const WRITER_SQL: &str = r#"
            SELECT c.media_id, c.media_type,
                   ARRAY_AGG(DISTINCT c.person_id) as writer_ids
            FROM {t_tmdb_crew} c
            WHERE (c.media_id, c.media_type) IN (
                      SELECT * FROM unnest($1::bigint[], $2::text[])
                  )
              AND c.job = 'Writer'
            GROUP BY c.media_id, c.media_type
            "#;
    for r in db.fetch(WRITER_SQL, &binds).await? {
        out.entry(row_key(&r, "media_id")?).or_default().writer_ids =
            row::opt_i64_array(&r, "writer_ids")?.unwrap_or_default();
    }

    // Batch: composer + cinematographer ids (cinematic DNA beyond the
    // director — the visual/audio language of a body of work)
    const DNA_SQL: &str = r#"
            SELECT c.media_id, c.media_type,
                   ARRAY_AGG(c.person_id) FILTER (WHERE c.job = 'Original Music Composer')
                       AS composer_ids,
                   ARRAY_AGG(c.person_id) FILTER (WHERE c.job = 'Director of Photography')
                       AS dp_ids
            FROM {t_tmdb_crew} c
            WHERE (c.media_id, c.media_type) IN (
                      SELECT * FROM unnest($1::bigint[], $2::text[])
                  )
              AND c.job IN ('Original Music Composer', 'Director of Photography')
            GROUP BY c.media_id, c.media_type
            "#;
    for r in db.fetch(DNA_SQL, &binds).await? {
        let e = out.entry(row_key(&r, "media_id")?).or_default();
        e.composer_ids = row::opt_i64_array(&r, "composer_ids")?.unwrap_or_default();
        e.dp_ids = row::opt_i64_array(&r, "dp_ids")?.unwrap_or_default();
    }

    // Batch: cast (top 5 per title, ordered) — names for display,
    // person_ids for transliteration-proof similarity.
    const CAST_SQL: &str = r#"
            SELECT c.media_id, c.media_type, p.name, c.person_id
            FROM {t_tmdb_cast} c
            JOIN {t_tmdb_people} p ON c.person_id = p.id
            WHERE (c.media_id, c.media_type) IN (
                      SELECT * FROM unnest($1::bigint[], $2::text[])
                  )
            ORDER BY c.cast_order ASC NULLS LAST
            "#;
    for r in db.fetch(CAST_SQL, &binds).await? {
        let e = out.entry(row_key(&r, "media_id")?).or_default();
        if e.cast_list.len() < 5 {
            if let Some(name) = row::opt_text(&r, "name")? {
                e.cast_list.push(name);
            }
            if let Some(pid) = row::opt_i64(&r, "person_id")? {
                e.cast_ids.push(pid);
            }
        }
    }

    // Batch: keywords (graceful degradation if tables missing)
    const KEYWORDS_SQL: &str = r#"
            SELECT mk.media_id, mk.media_type, k.name
            FROM {t_tmdb_media_keywords} mk
            JOIN {t_tmdb_keywords} k ON mk.keyword_id = k.id
            WHERE (mk.media_id, mk.media_type) IN (
                      SELECT * FROM unnest($1::bigint[], $2::text[])
                  )
            "#;
    match db.fetch(KEYWORDS_SQL, &binds).await {
        Ok(rows) => {
            for r in rows {
                if let Some(name) = row::opt_text(&r, "name")? {
                    out.entry(row_key(&r, "media_id")?).or_default().keywords.push(name);
                }
            }
        }
        Err(e) => match e.into_degraded("keywords") {
            // keywords table not found — keyword scoring disabled
            DbError::ChannelOff { .. } => {}
            real => return Err(real),
        },
    }

    // Batch: production companies
    const COMPANY_SQL: &str = r#"
            SELECT mc.media_id, mc.media_type, pc.name
            FROM {t_tmdb_media_companies} mc
            JOIN {t_tmdb_production_companies} pc ON mc.company_id = pc.id
            WHERE (mc.media_id, mc.media_type) IN (
                      SELECT * FROM unnest($1::bigint[], $2::text[])
                  )
            "#;
    for r in db.fetch(COMPANY_SQL, &binds).await? {
        if let Some(name) = row::opt_text(&r, "name")? {
            out.entry(row_key(&r, "media_id")?).or_default().companies.push(name);
        }
    }

    // Batch: networks (TV)
    const NETWORK_SQL: &str = r#"
            SELECT mn.media_id, mn.media_type, n.name
            FROM {t_tmdb_media_networks} mn
            JOIN {t_tmdb_networks} n ON mn.network_id = n.id
            WHERE (mn.media_id, mn.media_type) IN (
                      SELECT * FROM unnest($1::bigint[], $2::text[])
                  )
            "#;
    for r in db.fetch(NETWORK_SQL, &binds).await? {
        if let Some(name) = row::opt_text(&r, "name")? {
            out.entry(row_key(&r, "media_id")?).or_default().networks.push(name);
        }
    }

    // Batch: collection_ids + original_language (modality feature)
    const COLL_SQL: &str = r#"
            SELECT id, media_type, collection_id, original_language
            FROM {t_tmdb_media}
            WHERE (id, media_type) IN (SELECT * FROM unnest($1::bigint[], $2::text[]))
            "#;
    for r in db.fetch(COLL_SQL, &binds).await? {
        let e = out.entry(row_key(&r, "id")?).or_default();
        e.collection_id = row::opt_i64(&r, "collection_id")?;
        e.original_language = row::opt_text(&r, "original_language")?;
    }

    // Batch: cinematic structure tags (narrative/pacing/emotional_arc)
    // for the narrative-match + mood features. Graceful when enrichment
    // is partial.
    match crate::info::cinematic_tags(db, keys).await {
        Ok(tags) => {
            for (key, (narrative, pacing, arc)) in tags {
                let e = out.entry(key).or_default();
                e.narrative = narrative;
                e.pacing = pacing;
                e.emotional_arc = arc;
            }
        }
        Err(e) => match e.into_degraded("cinematic") {
            // tmdb_cinematic table missing — narrative feature off
            DbError::ChannelOff { .. } => {}
            real => return Err(real),
        },
    }

    Ok(out)
}

/// `_vote_floor` — TV vote counts run an order of magnitude below
/// movies on TMDB; a flat floor starves tv seeds.
pub fn vote_floor_for(media_type: Option<&str>) -> i64 {
    // mirror config.VOTE_FLOOR_MOVIE / VOTE_FLOOR_TV (both 500 today —
    // the split exists so a tv-specific floor can diverge if warranted)
    match media_type {
        Some("tv") => 500,
        _ => 500,
    }
}

/// rating-ordered complement budget to the popularity slice (queries.py)
pub const QUALITY_SLICE: i64 = 40;

/// Per-medium KNN facts. The embedding columns live on the split fact
/// tables (schema.sql §2) — the tmdb_media compatibility view does NOT
/// expose them (a view's column list is fixed at CREATE time), so the
/// KNN channels query the tables themselves.
struct KnnMedium {
    table: &'static str,
    title: &'static str,
    date: &'static str,
    coll: &'static str,
    gmap: &'static str,
    gid: &'static str,
}

const KNN_MOVIE: KnnMedium = KnnMedium {
    table: "tmdb_movies",
    title: "title",
    date: "release_date",
    coll: "collection_id",
    gmap: "tmdb_movie_genres_map",
    gid: "movie_id",
};
const KNN_TV: KnnMedium = KnnMedium {
    table: "tmdb_tv",
    title: "name",
    date: "first_air_date",
    coll: "NULL::bigint",
    gmap: "tmdb_tv_genres_map",
    gid: "tv_id",
};

/// One medium's arm of a KNN recall: top-`limit` rows by cosine.
///
/// The arm keeps its own ORDER BY + LIMIT (and the seed vector comes
/// from a same-statement subquery, not a bind parameter — passing it
/// as a parameter produced wrong distances) so the planner can serve
/// it from the medium's ANN index instead of sorting the whole table.
/// The id exclusion only applies in the seed's OWN medium: movie 155
/// stays a candidate for tv-seed 155 (ids collide across media).
fn knn_arm_sql(
    db: &Db,
    mt: &str,
    emb: &str,
    seed_mt: &str,
    vote_floor: i64,
) -> Result<String, DbError> {
    let s = if mt == "tv" { &KNN_TV } else { &KNN_MOVIE };
    let seed = if seed_mt == "tv" { &KNN_TV } else { &KNN_MOVIE };
    let excl = if mt == seed_mt {
        "\n          AND c.id != $1"
    } else {
        ""
    };
    Ok(format!(
        r#"
        WITH seed AS (SELECT {emb} AS v FROM {seed_table} WHERE id = $1)
        SELECT c.id, c.{title} AS title, c.{title} AS title_en,
               '{mt}'::text AS media_type,
               c.overview, c.overview AS overview_en,
               c.vote_average::float, c.vote_count::int,
               c.popularity::float, c.poster_path, {coll} AS collection_id,
               EXTRACT(YEAR FROM c.{date})::int AS release_year,
               ARRAY(
                   SELECT g.name FROM {genres_table} g
                   JOIN {gmap} gm ON gm.genre_id = g.id
                   WHERE gm.{gid} = c.id
               ) AS genres,
               GREATEST(0.0, 1 - (c.{emb} <=> (SELECT v FROM seed)))
                   AS knn_similarity
        FROM {table} c
        WHERE c.{emb} IS NOT NULL{excl}
          AND c.vote_average >= 5.5
          AND c.vote_count >= {vote_floor}
        ORDER BY c.{emb} <=> (SELECT v FROM seed)
        LIMIT $2
    "#,
        emb = emb,
        seed_table = db.map().name(seed.table)?,
        title = s.title,
        mt = mt,
        coll = s.coll,
        date = s.date,
        genres_table = db.map().name("tmdb_genres")?,
        gmap = db.map().name(s.gmap)?,
        gid = s.gid,
        table = db.map().name(s.table)?,
        excl = excl,
        vote_floor = vote_floor,
    ))
}

/// `generate_knn_candidates` — candidates whose overview embedding is
/// nearest to the seed's, via pgvector `<=>`. NOT gated on genre
/// overlap: close-in-spirit titles from other genres surface here.
/// Rows carry `via="knn"` + `knn_similarity`.
///
/// Degrade: a missing embedding column / vector extension / fact table
/// returns an EMPTY list (the Python latches the channel off per
/// column until restart — the latch itself lands with the service
/// layer, which owns process-global state).
pub async fn generate_knn_candidates(
    db: &Db,
    seed_id: i64,
    seed_media_type: &str,
    limit: i64,
    allow_cross_media: bool,
    emb_column: &str,
    floor_override: Option<i64>,
) -> Result<Vec<CandidateRow>, DbError> {
    let media: Vec<&str> = if allow_cross_media {
        vec!["movie", "tv"]
    } else {
        vec![seed_media_type]
    };
    let floor = floor_override
        .unwrap_or_else(|| vote_floor_for((!allow_cross_media).then_some(seed_media_type)));

    let arms: Vec<String> = media
        .iter()
        .map(|mt| knn_arm_sql(db, mt, emb_column, seed_media_type, floor))
        .collect::<Result<_, _>>()?;
    if arms.is_empty() {
        return Ok(Vec::new());
    }
    let sql = if arms.len() == 1 {
        arms.into_iter().next().unwrap()
    } else {
        // two arms merged in SQL; each arm's own ORDER BY + LIMIT lets
        // its ANN index serve it, the outer merge sorts the survivors
        format!(
            "({a})\nUNION ALL\n({b})\nORDER BY knn_similarity DESC\nLIMIT $2",
            a = arms[0],
            b = arms[1]
        )
    };

    // ef_search must be raised per session for pgvector's hnsw indexes
    // to return deep-enough candidate lists — on the SAME connection
    // the query runs on (a pool-level SET may land on another one).
    let resolved = db.sql(&sql)?;
    let rows = match db
        .set_and_fetch(
            "SET hnsw.ef_search = 400",
            &resolved,
            &[("seed", Bind::I64(seed_id)), ("limit", Bind::I64(limit))],
        )
        .await
    {
        Ok(r) => r,
        // only the four missing-dependency codes degrade the channel;
        // anything else (connection loss, syntax) is a real failure
        Err(e) => match e.into_degraded("knn") {
            DbError::ChannelOff { .. } => return Ok(Vec::new()),
            real => return Err(real),
        },
    };

    rows.iter()
        .map(|r| -> Result<CandidateRow, DbError> {
            let mut c = CandidateRow::from_recall_row(r)?;
            c.via = Some("knn".to_string());
            c.knn_similarity = Some(c.knn_similarity.unwrap_or(0.0));
            Ok(c)
        })
        .collect::<Result<Vec<_>, _>>()
}
