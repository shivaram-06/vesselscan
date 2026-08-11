# Universal VesselScan AI

Hardware-agnostic diagnostic bridge that turns the raw PPG stream of *any*
BLE-enabled wearable into a single, normalised SDPPG diagnostic stream.

> **Not a medical device.** The bundled risk coefficients are calibration
> placeholders (see [Clinical calibration](#clinical-calibration)). Nothing here
> is validated for clinical use.

## Architecture

The flow is linear — no back-loops — so a prediction is always based on the
cleanest version of a single window.

| Stage | Module | What happens |
| --- | --- | --- |
| 1. Universal handshake | `gatt.py`, `bridge.py` | Scan for BLE peripherals, identify the manufacturer and select the matching GATT translation profile. |
| 2. Batch buffering | `ring_buffer.py`, `bridge.py` | Decoded samples land in a circular 15-second ring buffer; full windows are uploaded as async background tasks. |
| 3. Cloud ingestion | `api.py`, `dsp.py` | The normalised payload hits Cloud Run, where the window is resampled, de-hummed, band-passed and min-max scaled. |
| 4. SDPPG extraction | `sqi.py`, `sdppg.py`, `prevent.py` | The quality gate runs, then the second derivative's `a`–`e` landmarks are extracted and folded into a risk estimate. |

### Device compatibility

| Vendor | Service / characteristic | Nominal rate | Packet format |
| --- | --- | --- | --- |
| Apple Watch (Series 6+) | `0x180D` / `0x2A37` | 1 Hz | Heart Rate Measurement (HealthKit batches) |
| Garmin (Connect IQ) | `0xFFE0` / `0xFFE1` | 25 Hz | packed uint16 LE |
| WearOS (Samsung/Pixel) | `0x180D` / `0x2A37` | 50 Hz | packed uint16 LE |
| Generic BLE (Fire-Boltt etc.) | `0xFFE0` / `0xFFE1` | 100 Hz | ASCII over BLE UART |

`identify_device()` matches on the advertised name first, then on advertised
service UUIDs, and falls back to the generic serial profile.

Everything downstream of the profile runs at 100 Hz: anything slower is
reconstructed with a cubic spline so the small `c`–`e` inflections of the second
derivative survive.

## Accuracy protocol

- **Signal Quality Index** (`sqi.py`) — a window is rejected when
  non-physiological sample-to-sample jumps cover more than 15% of it, or when
  the composite score (artefacts, perfusion, spectral purity) drops below 0.6.
  The gate runs *before* the band-pass, since filtering would otherwise hide the
  artefacts it exists to catch.
- **Sensor drift** — every window is min-max scaled into `[0, 1]`, so absolute
  sensor voltage never reaches the model.
- **Ambient light / skin tone** — out-of-band spectral outliers are suppressed
  with an adaptive (median + MAD) threshold in the frequency domain.
- **Cross-platform latency** — uploads run as background tasks, so a slow BLE
  connection interval never stalls acquisition.
- **Immutable audit trail** (`audit.py`) — each scan archives its raw waveform
  and verdict under a SHA-256 hash chain, in Google Cloud Storage or on disk.
  `GET /v1/audit/verify` recomputes the chain end to end.

## Usage

```bash
pip install -e ".[dev]"
pytest
uvicorn vesselscan.api:app --reload
```

Submit a window:

```bash
curl -X POST localhost:8000/v1/scans -H 'content-type: application/json' -d '{
  "vendor": "wearos",
  "sample_rate_hz": 50,
  "samples": [ ... ],
  "patient": {"age_years": 52, "sex": "male", "ethnicity": "south_asian"}
}'
```

Stream from a real watch:

```python
from vesselscan import UniversalBridge
from vesselscan.transports import BleakTransport

bridge = UniversalBridge(BleakTransport())
await bridge.run(upload_batch)  # one call per filled 15 s window
```

`python -m examples.simulate_scan` runs the whole pipeline on a synthetic
waveform without any hardware.

### Configuration

| Variable | Purpose |
| --- | --- |
| `VESSELSCAN_GCS_BUCKET` | Store the audit trail in Google Cloud Storage. |
| `VESSELSCAN_AUDIT_DIR` | Local audit directory when no bucket is set (default `/tmp/vesselscan-audit`). |
| `VESSELSCAN_API_KEY` | When set, every request must carry a matching `X-API-Key` header. Set it for any deployment — the endpoints carry patient data. |

`scan_id` is optional and, when supplied, must match `[A-Za-z0-9_-]{1,64}` (it becomes an
object key). Submitting an identifier that is already archived returns `409` rather than
overwriting the entry.

## Clinical calibration

`src/vesselscan/data/prevent_coefficients.json` mirrors the *structure* of the
AHA PREVENT total-CVD equations (sex-specific linear predictor over centred
clinical terms, logistic link), but the coefficients and the ethnicity modifiers
— including the South Asian modifier — are internal estimates. Replace them with
the published values and validate against cohort data before drawing any
clinical conclusion from an output.
