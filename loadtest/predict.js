// k6 load test for the GridToEv prediction API.
//
// Run:  k6 run loadtest/predict.js
// Pick the number of users:  k6 run -e VUS=10 loadtest/predict.js
// Pick another endpoint:  k6 run -e TARGET=health loadtest/predict.js
//
// TARGET: health  -> GET  /health                (no model work, the baseline)
//         dataset -> POST /predict/from-dataset  (one prediction, the default)
//         latest  -> GET  /predict/latest        (two predictions)

import http from 'k6/http';
import { check } from 'k6';

const BASE_URL = __ENV.BASE_URL || 'http://127.0.0.1:8000';
const TARGET = __ENV.TARGET || 'dataset';

const VUS = Number(__ENV.VUS || 10);

// Virtual users ("VUs") each send a request, wait for the answer, then send the next.
// One load level per run: with several levels in one run, slow requests from one level
// spill into the next and distort it.
export const options = {
  vus: VUS,
  duration: '20s',
  thresholds: { http_req_failed: ['rate<0.01'] },
  summaryTrendStats: ['med', 'p(95)', 'p(99)', 'max'],
};

// Runs once before the test: ask the API which timestamps it has data for.
export function setup() {
  const res = http.get(`${BASE_URL}/dataset/available-times?limit=500`);
  if (res.status !== 200) {
    throw new Error(`API not ready: status ${res.status}. Is uvicorn running?`);
  }
  // The newest timestamp has no 60-minute row, so the API rightly answers 404 for it.
  return { times: res.json('issue_timestamps_utc').slice(0, -1) };
}

function send(data) {
  if (TARGET === 'health') {
    return http.get(`${BASE_URL}/health`);
  }
  if (TARGET === 'latest') {
    return http.get(`${BASE_URL}/predict/latest`);
  }
  // Pick a random timestamp so the test is not the same request over and over.
  const time = data.times[Math.floor(Math.random() * data.times.length)];
  const body = JSON.stringify({
    issue_timestamp_utc: time,
    forecast_horizon_minutes: Math.random() < 0.5 ? 30 : 60,
  });
  return http.post(`${BASE_URL}/predict/from-dataset`, body, {
    headers: { 'Content-Type': 'application/json' },
  });
}

export default function (data) {
  const res = send(data);
  check(res, { 'status is 200': (r) => r.status === 200 });
}
