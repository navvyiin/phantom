CREATE TABLE IF NOT EXISTS scenes (
  scene_id VARCHAR PRIMARY KEY,
  acquired_at TIMESTAMP NOT NULL,
  source_uri VARCHAR NOT NULL,
  source_sha256 VARCHAR NOT NULL,
  processing_version VARCHAR NOT NULL,
  config_hash VARCHAR NOT NULL,
  region VARCHAR,
  sea_state VARCHAR,
  manifest_json JSON
);

CREATE TABLE IF NOT EXISTS detections (
  detection_id VARCHAR PRIMARY KEY,
  scene_id VARCHAR NOT NULL,
  acquired_at TIMESTAMP NOT NULL,
  lon DOUBLE NOT NULL,
  lat DOUBLE NOT NULL,
  x_m DOUBLE,
  y_m DOUBLE,
  length_m DOUBLE,
  length_lower_m DOUBLE,
  length_upper_m DOUBLE,
  orientation_rad DOUBLE,
  score_raw DOUBLE NOT NULL,
  score_calibrated DOUBLE,
  null_p_value DOUBLE,
  fdr_q_value DOUBLE,
  aleatoric_uncertainty DOUBLE,
  epistemic_uncertainty DOUBLE,
  ais_match BOOLEAN,
  association_probability DOUBLE,
  ais_coverage_reliability DOUBLE,
  dark_posterior DOUBLE,
  model_version VARCHAR NOT NULL,
  processing_run_id VARCHAR NOT NULL,
  attributes_json JSON
);

CREATE TABLE IF NOT EXISTS ais_tracks (
  track_id VARCHAR NOT NULL,
  timestamp TIMESTAMP NOT NULL,
  lon DOUBLE NOT NULL,
  lat DOUBLE NOT NULL,
  sog_knots DOUBLE,
  cog_degrees DOUBLE,
  message_source VARCHAR,
  reception_region VARCHAR,
  position_covariance_json JSON,
  PRIMARY KEY(track_id, timestamp)
);

CREATE TABLE IF NOT EXISTS associations (
  detection_id VARCHAR NOT NULL,
  track_id VARCHAR,
  association_probability DOUBLE NOT NULL,
  mahalanobis_squared DOUBLE,
  time_delta_seconds DOUBLE,
  distance_m DOUBLE,
  unmatched_probability DOUBLE NOT NULL,
  association_run_id VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS agent_runs (
  run_id VARCHAR PRIMARY KEY,
  created_at TIMESTAMP NOT NULL,
  question VARCHAR NOT NULL,
  answer VARCHAR,
  tool_trace_json JSON,
  numeric_claims_json JSON,
  latency_ms DOUBLE,
  cost_usd DOUBLE,
  model_name VARCHAR,
  prompt_version VARCHAR,
  error VARCHAR
);
