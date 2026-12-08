# Heavy-Edge Discovery Report: Banks in Armenia: Commercial banks

- **CategoryNode**: `category_0832e0c28f595cf1` | Active real members: **17** | Excluded noise: **1**
- **Temporal / Registry Anchor**: Central Bank of Armenia licensed-bank registry fetched 2026-12-05; entity archive attributes retain their historical scope.
- **Fact Table Grounding**: **105/105 (100.0%)** verified cells | Stripped ungrounded cells: **0**
- **Heavy Edges Discovered**: **2** (unwrapped=**2**, optional_wrapped=**0**)

## Excluded Parsing Noise
- `legal successor` (entity_bb24e40dfb2e7565): Business succession concept linked from explanatory prose; not a bank.

## Grounded Low-Salience Columns
| Column | Display Name | Type | Unit | Source Scope | Coverage | Unique ID? |
| --- | --- | --- | --- | --- | ---: | --- |
| **founding_year** | founding year | `date` | - | `entity_archive` | 82% | `False` |
| **corporate_legal_form** | corporate legal form | `categorical` | - | `entity_archive` | 82% | `False` |
| **headquarters_city** | headquarters city | `categorical` | - | `entity_archive` | 76% | `False` |
| **in_current_registry** | current registry membership | `boolean` | - | `external_registry` | 94% | `False` |
| **license_number** | license number | `ordinal_id` | - | `external_registry` | 94% | `False` |
| **license_issuance_date** | license issuance date | `date` | - | `external_registry` | 94% | `False` |
| **bank_code** | bank code | `ordinal_id` | - | `external_registry` | 94% | `False` |

## Discovered Heavy Edges (CategoryNode → EntityNode)
---
### Edge #1: `edge_363b280370351e45` (`candidate_funnel` / `cross_source_alignment` / `unwrapped`)
- **Target EntityNode**: **Evocabank** (`entity_d7a1ed9203125316`)
- **Columns Used**: `corporate_legal_form, license_number, bank_code` | **Source Kinds**: `external_webpage, mini_wiki_markdown, wikipedia_article_text`
- **Tri-State Coverage**: satisfied=**1** | not_satisfied=**16** | insufficient_evidence=**0**
- **Machine Spec**: `corporate_legal_form == Open joint-stock company AND license_number <= 57 AND bank_code >= 16600 -> Evocabank (LOO=[2, 2, 3])`
- **Relation (NL)**: Unique member of Banks in Armenia: Commercial banks (Central Bank of Armenia licensed-bank registry fetched 2026-12-05; entity archive attributes retain their historical scope.) that simultaneously satisfies: (1) corporate legal form is Open joint-stock company; (2) license number is at most 57; (3) bank code is at least 16600.

#### Computation / Verification Summary
```json
{
  "type": "set_intersection",
  "total_candidates": 17,
  "satisfied_count": 1,
  "falsified_count": 16,
  "insufficient_count": 0,
  "leave_one_out_counts": [
    2,
    2,
    3
  ]
}
```

---
### Edge #2: `edge_79bca5ef69ea9173` (`candidate_funnel` / `cross_source_alignment` / `unwrapped`)
- **Target EntityNode**: **Evocabank** (`entity_d7a1ed9203125316`)
- **Columns Used**: `corporate_legal_form, license_issuance_date, bank_code` | **Source Kinds**: `external_webpage, mini_wiki_markdown, wikipedia_article_text`
- **Tri-State Coverage**: satisfied=**1** | not_satisfied=**16** | insufficient_evidence=**0**
- **Machine Spec**: `corporate_legal_form == Open joint-stock company AND license_issuance_date <= 1993-12-20 AND bank_code >= 16600 -> Evocabank (LOO=[2, 2, 3])`
- **Relation (NL)**: Unique member of Banks in Armenia: Commercial banks (Central Bank of Armenia licensed-bank registry fetched 2026-12-05; entity archive attributes retain their historical scope.) that simultaneously satisfies: (1) corporate legal form is Open joint-stock company; (2) license issuance date is on or before 1993-12-20; (3) bank code is at least 16600.

#### Computation / Verification Summary
```json
{
  "type": "set_intersection",
  "total_candidates": 17,
  "satisfied_count": 1,
  "falsified_count": 16,
  "insufficient_count": 0,
  "leave_one_out_counts": [
    2,
    2,
    3
  ]
}
```
