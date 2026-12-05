# Intelligent Adaptive Communication Receiver — Phase 2

This repository contains the Phase-II adaptive digital communication
receiver developed for the B.Tech. ECE project. The system generates
information frames, applies channel impairments, estimates the modulation,
selects a demodulator, and measures recovered-link performance.

## Phase-II contribution

- BPSK, QPSK, 8-PSK, and 16-QAM modulation and demodulation.
- Block-Rayleigh fading, AWGN, phase offset, and frequency offset.
- Simulator-aided channel and carrier correction.
- Penalized constellation-distance modulation estimation.
- Adaptive demodulation with BER, SER, decision accuracy, packet success,
  and effective throughput.
- Fixed-QPSK comparison under the same experiment settings.

## Receiver assumptions

The Phase-II link experiment is an idealized simulation. The transmitter
simulation exposes the exact fading coefficient and carrier offsets to the
receiver, which uses those values for correction. It does not transmit or
estimate pilots. The reported link metrics therefore measure adaptive
demodulation with perfect synchronization/channel side information, not a
practical pilot-based receiver. Pilot-based estimation and SDR validation
remain future work.

Run the communication experiment with:

```bash
python scripts/run_phase2_link.py --frames 200 \
  --output artifacts/phase2-link-results.png
```

The complete numerical record is stored in
`artifacts/phase2-link-results.json`. The report uses separate Phase-II
figures for BER, SER, decision accuracy, packet success, throughput, and
adaptive-versus-fixed comparisons.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The report package contains `MainFile.tex`, the SVNIT style dependency,
`MainFile.pdf`, all individual result figures, the JSON result record, the
communication module, experiment driver, and tests.

See [Phase 1 results](PHASE2_RESULTS.md), the
[Phase 2 evaluation](FINAL_PHASE2_REPORT.md), and the
[project scope](PHASE2_SCOPE.md) for experiment details and limitations.
