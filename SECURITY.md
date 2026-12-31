# Security Policy

## Scope

`tremor-ruler` is an experimental movement-signal research tool. It is **not** a medical device, makes **no** diagnostic claims, and performs **no** clinical validation.

## Data Handling

- Do **not** commit videos, extracted frames, hand trajectories, or personally identifying information to this repository or to issues/pull requests.
- Video processing runs locally after caching the official MediaPipe hand-landmark `.task` model (~8 MB) into `~/.cache/tremor-ruler/`. No frames, landmarks, or derived metrics are transmitted over the network by this repository.
- Video of a person's hand or body can be identifying; keep clinical or third-party recordings strictly local and out of non-BAA cloud services.

## Reporting Vulnerabilities

Please open a private GitHub security advisory on this repository for any security or privacy issue.
