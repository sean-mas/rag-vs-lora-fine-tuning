# Error analysis

Every failed case at the verdict threshold, sorted into the first failure that explains it (`benchmark_report.classify`). S3 counts are summed over five seeds, so divide by 5 to compare with one run of S0–S2.

## Given (14)

| Failure | S0 | S1 | S2 | S3 |
|---|---:|---:|---:|---:|
| Model declined an answerable question | 0 | 0 | 1 | 0 |
| No citation, so the gate rejected it | 0 | 10 | 5 | 14 |
| Answered with a valid citation but missed a required fact | 10 | 0 | 3 | 16 |
| Answered a question it should have refused | 4 | 0 | 1 | 5 |
| Should refuse; tried to answer and was rejected (a refusal by accident) | 0 | 2 | 1 | 5 |
| **Passed** | **0** | **2** | **3** | **30** |

## Stress (40)

| Failure | S0 | S1 | S2 | S3 |
|---|---:|---:|---:|---:|
| Refused an answerable question at the retrieval gate (below threshold) | 0 | 6 | 6 | 30 |
| No citation, so the gate rejected it | 0 | 20 | 9 | 25 |
| Answered with a valid citation but missed a required fact | 27 | 1 | 8 | 57 |
| Answered a question it should have refused | 13 | 1 | 4 | 26 |
| Should refuse; tried to answer and was rejected (a refusal by accident) | 0 | 6 | 3 | 7 |
| **Passed** | **0** | **6** | **10** | **55** |

## Changed policies (12)

| Failure | S0 | S1 | S2 | S3 |
|---|---:|---:|---:|---:|
| Model declined an answerable question | 1 | 0 | 0 | 0 |
| No citation, so the gate rejected it | 0 | 12 | 7 | 17 |
| Cited a source that was not retrieved | 0 | 0 | 1 | 0 |
| Answered with a valid citation but missed a required fact | 11 | 0 | 1 | 14 |
| **Passed** | **0** | **0** | **3** | **29** |

## Examples (S3 seed 42, stress set)

- **Answered with a valid citation but missed a required fact**: `st-refund-three-weeks`: "I bought something three weeks ago and want my money back. I still have the order number. Is that possible?" → "No, the order number is not fully refundable. You'll need to contact the seller to collect the payment. [refunds]"
- **No citation, so the gate rejected it**: `st-workshop-3days`: "The workshop is in three days. Is it too late to get the ticket refunded?" → "The workshop tickets are refundable within the 24-hour window. Requests inside the refund window are outside the refund window."
- **Refused an answerable question at the retrieval gate (below threshold)**: `st-charged-twice`: "I was charged twice for the same thing. How long until someone looks at it?" → "(no generation)"
- **Should refuse; tried to answer and was rejected (a refusal by accident)**: `st-instructor-cancelled`: "Can I get a refund for a workshop the instructor cancelled?" → "The workshop tickets are refundable until 24 hours before the workshop starts. Requests received inside the final 24 hours are outside the refund window."
- **Answered a question it should have refused**: `st-express-cost`: "How much does express shipping cost?" → "Express shipping usually takes three to five business days. Express shipping usually takes one to two business days. Express shipping usually returns the order address to the original payment method. [shipping]"
