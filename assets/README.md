# Assets

No screenshots are included by default. Do not add generated or fake demo images.

When preparing a public GitHub page, manually capture screenshots from the local Gradio app and place them under:

```text
assets/screenshots/
```

Suggested files:

```text
assets/screenshots/evidence_first_demo.png
assets/screenshots/multi_algorithm_demo.png
assets/screenshots/insufficient_evidence_demo.png
```

Suggested screenshot contents:

- `evidence_first_demo.png`: show evidence status, current index version, and Top-3 paper evidence cards before the local summary.
- `multi_algorithm_demo.png`: show a question mentioning FedProx and FedBN, with direct evidence from both papers.
- `insufficient_evidence_demo.png`: show a production security aggregation detail question returning `evidence_status=insufficient`.

The generated summary area should be visibly labeled as **Experimental local summary** and should not be presented as the primary source of truth.
