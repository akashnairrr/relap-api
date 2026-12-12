CREATE TABLE IF NOT EXISTS races (
    season      integer NOT NULL,
    round       integer NOT NULL,
    event_name  text    NOT NULL,
    country     text,
    location    text,
    race_date   date,
    is_demo     boolean NOT NULL DEFAULT false,
    PRIMARY KEY (season, round)
);

CREATE TABLE IF NOT EXISTS race_models (
    season          integer NOT NULL,
    round           integer NOT NULL,
    model           jsonb   NOT NULL,
    quality         jsonb   NOT NULL,
    engine_version  text    NOT NULL,
    fastf1_version  text,
    fitted_at       timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (season, round),
    FOREIGN KEY (season, round) REFERENCES races (season, round) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS precompute_runs (
    id       serial PRIMARY KEY,
    season   integer NOT NULL,
    round    integer,
    ok       boolean NOT NULL,
    message  text,
    ran_at   timestamptz NOT NULL DEFAULT now()
);
