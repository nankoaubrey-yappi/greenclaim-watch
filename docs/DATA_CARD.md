# Data card: ClimateBERT environmental_claims

- **Origin:** Hugging Face `climatebert/environmental_claims` (sentences from corporate reports, annotated as environmental claim or not).
- **Licence:** TO VERIFY on the dataset card (believed CC BY-NC-SA 4.0: non-commercial, share-alike, attribution). Date checked: __
- **Task:** binary sentence classification (label 1 = environmental claim).
- **Splits:** official train / validation / test. Test set untouched until `--final`.
- **Size and class balance:** fill from `ds` after loading: __
- **Known biases / limits:** English only; corporate-report register; labels mark *claims*, NOT greenwashing; annotators' subjectivity on borderline sentences; possible company/sector skew.
- **Own demo excerpts:** short quotes with citation (company, document, page, URL, date). Used for qualitative demo only, never for training or metrics.
- **Personal data:** none expected.
