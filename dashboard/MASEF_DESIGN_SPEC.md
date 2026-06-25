# MASEF — Design Spec

## Concept

MASEF should read like an instrument panel, not a SaaS marketing dashboard: dense readouts, hairline dividers, monospace numbers, sharp corners. The one piece of real visual flourish is a thin colored rail that physically traces how data moves through the system — ingest, validate, browse, run, measure, visualize.

The palette and structure come directly from your own sketch rather than an arbitrary brand kit: blue marks navigation/data sections, orange marks the execution pipeline (run → metrics → visualization), red is reserved exclusively for validation failures. Three colors, three jobs, learned once and reliable everywhere — nothing decorative.

## Assumptions to confirm

A few labels in the sketch were hard to make out — built with these guesses, flag anything wrong:

- **MASEF** — used as-is, no expansion assumed.
- Tab 2 read as "What" → labeled **Overview** below.
- Tab 3 read as "Torch" → labeled **Training** below (assumed model/training context — say so if this should literally be PyTorch-specific).
- The three tag-shaped icons hanging under the dashboard → treated as **export formats** (CSV / JSON / Report) attached to the Artifacts tab.
- The right-hand pipeline (Run Options → Metric Choice → VIS) → modeled as living *inside* the Performance tab rather than a permanent rail across all four tabs, to keep Artifacts/Overview/Training uncluttered. Say the word if you want it persistent instead.

## Flow

```
[Input]  ─┐
[Table]  ─┴─► Upload ─► Schema preview ─► Validation (warning / error)
                                              │
                                              ▼
                                    ┌────────────────────┐
                                    │      DASHBOARD      │
                                    │  Artifacts | Overview │
                                    │  Training | Performance│
                                    └─────────┬───────────┘
                                              │ (inside Performance)
                                              ▼
                                       Run Options
                                              │
                                              ▼
                                       Metric Choice
                                              │
                                              ▼
                                        Visualization
```

## Visual identity

### Palette

| Token | Hex | Role |
|---|---|---|
| `bg-base` | `#0A0E13` | App background — cool near-black, not pure void |
| `bg-surface` | `#12171F` | Panels, cards |
| `bg-surface-raised` | `#1A2129` | Hover / active surface |
| `border-hairline` | `#232C37` | 1px dividers — does the elevation work shadows usually do |
| `text-primary` | `#EDEFF2` | Body text, headings |
| `text-muted` | `#8A94A3` | Secondary text, labels |
| `text-faint` | `#545E6B` | Disabled, placeholder |
| `accent-blue` | `#5B8DEF` | Navigation, active tab, dashboard sections |
| `accent-orange` | `#F2924A` | Execution pipeline — Run / Metric / Vis, the connecting rail |
| `accent-red` | `#E5484D` | Errors only — never decorative |
| `accent-amber` | `#D9A441` | Warnings — distinct from both red and orange |
| `accent-green` | `#4FBF8B` | Success / validated states |

No purple, no indigo, no gradient accents. Three functional colors carry the entire system.

### Type

Three roles, deliberately not the Inter + JetBrains Mono pairing everything defaults to:

| Role | Face | Used for |
|---|---|---|
| Display | **Space Grotesk** | Wordmark, page title, section headers — used sparingly |
| Body / UI | **IBM Plex Sans** | Nav labels, buttons, descriptions, copy |
| Data / Mono | **IBM Plex Mono** | Schema fields, metric values, timestamps, status badges, tab labels (tracked-out uppercase) |

Scale: title 28/32 semibold, section header 18 medium, body 14 regular, meta/caption 12-13, mono data 13 with slightly increased letter-spacing on short labels.

### Layout language

- Radius: ~2px everywhere — almost sharp, never bubbly.
- Elevation via `border-hairline` + background-luminance steps, not box-shadow.
- A barely-there engineering-grid texture (~3% opacity) on `bg-base` — texture, not a feature.
- Density over whitespace: this is a working panel, not a landing page.

## Layout

```
┌──────────────────────────────────────────────────────────────────────────┐
│ MASEF                    ● run idle                          profile ▾   │
├───────────────┬──────────────────────────────────┬───────────────────────┤
│ DATA INTAKE   │ ARTIFACTS  OVERVIEW  TRAINING  PERFORMANCE                │
│               │ ──────────────────────────────────                       │
│ ○ Input       │                                                          │
│ ○ Table       │   dense tab content — tables, lists, mono values        │
│               │                                                          │
│ [ Upload ]    │   (Performance tab only, right side becomes:)            │
│               │                                       ┌────────────────┐ │
│ SCHEMA        │                                       │  RUN OPTIONS   │ │
│ field   type  │                                       └───────┬────────┘ │
│ id      int   │                                               │          │
│ ts      date  │                                       ┌───────▼────────┐ │
│ val     float │                                       │  METRIC CHOICE │ │
│               │                                       └───────┬────────┘ │
│ ⚠ 1 warning   │                                               │          │
│ ✕ 0 errors    │                                       ┌───────▼────────┐ │
│               │                                       │      VIS       │ │
│ [Commit schema]│  [CSV] [JSON] [Report]  ← Artifacts tab only            │
└───────────────┴──────────────────────────────────┴───────────────────────┘
```

## Components

**Data Intake (left rail)**
- Source toggle: Input / Table
- Upload dropzone — idle, dragging, uploading (progress), done states
- Schema preview — compact monospace field/type table, auto-detected
- Validation list — inline rows, warning (amber) vs error (red), each with a specific message, not a generic "invalid file"
- Commit schema button (the "PUT") — idle / loading / success

**Dashboard shell**
- Underline tab bar, not pill buttons — four tabs, tracked-out mono labels
- Artifacts: list of generated outputs + the three export tag buttons (CSV / JSON / Report), styled like literal tear-off tags echoing the sketch
- Overview: summary of the active dataset/run
- Training: training/model-related data and logs
- Performance: metrics summary + the Run Pipeline below

**Run Pipeline (inside Performance)**
- Run Options — checklist-style config for the run
- Metric Choice — multi-select checklist of available metrics
- Visualization — chart rendered from selected metrics
- A literal 1-2px orange rail connects the three vertically, top to bottom. This is the signature element of the whole product — the one place visual boldness gets spent. Everything else stays quiet around it.

## States & voice

- Empty states are invitations, not apologies: "No artifacts yet — run a job to generate one."
- Errors are specific and in the interface's voice: "Column `revenue` expected type `float`, got `string`" — never "Invalid file."
- Buttons name the action they perform and keep that name through the whole flow: "Commit schema" → toast says "Schema committed," not "Success."
- Active voice throughout, sentence case, no filler.

## Motion

One orchestrated moment: a quick calibration-sweep line across the top bar on load, echoing an instrument boot sequence. Everything else is restrained — thin underline grows on tab hover, pipeline rail nodes pulse once when a stage completes. No scroll-triggered reveals, no floating decoration. `prefers-reduced-motion` disables all of it.

## Responsive & accessibility floor

- Below ~960px, the Data Intake rail and Run Pipeline collapse into drawers.
- Visible keyboard focus rings on every interactive element (use `accent-blue`, 2px offset).
- Text contrast checked against `bg-base`/`bg-surface` at body sizes.
