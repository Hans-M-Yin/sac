# Heavy-Edge Discovery Report: Largest power stations: Timeline of the largest power plants in the world

- **CategoryNode**: `category_d67a72d8b821d393` | Active real members: **14** | Excluded noise: **0**
- **Temporal Anchor**: archive snapshot, December 2026
- **Fact Table Grounding**: **96/96 (100.0%)** verified cells | Stripped ungrounded cells: **0**
- **Heavy Edges Discovered**: **4** (non_numeric=**2**, numeric=**2** | unwrapped=**3**, optional_wrapped=**1**)

- **Extraction Notes**: All 14 snapshot entries retained. Niagara Power Plant maps to Schoellkopf; the Adams archive covers the surviving transformer house and historical plant. Geographic categories are normalized inferences from stated locations. Dates and capacities describe different historical phases and should not be interpreted as simultaneous measurements. Adam Beck combined capacity is excluded because the requested entity is Station I. External capacity coverage is limited to 3/14 entities: the previously archived USGS summary is not a complete registry. No absence-based membership claims are made. Two new external fetches produced a raw PDF and an EIA narrative; neither supplies cells below. Every known quotation was verified character-for-character against its archived file.

## Grounded Low-Salience Columns
| Column | Display Name | Type | Unit | Source Scope | Source Name | Coverage |
| --- | --- | --- | --- | --- | --- | ---: |
| **country** | country | `string_list` | - | `entity_archive` | Wikipedia entity archive | 100% |
| **continent** | continent | `categorical` | - | `entity_archive` | Wikipedia entity archive | 100% |
| **energy_source** | energy source | `categorical` | - | `entity_archive` | Wikipedia entity archive | 100% |
| **operational_status** | operational status | `categorical` | - | `entity_archive` | Wikipedia entity archive | 100% |
| **construction_year** | construction year | `date` | - | `entity_archive` | Wikipedia entity archive | 79% |
| **opening_year** | opening year | `date` | - | `entity_archive` | Wikipedia entity archive | 100% |
| **installed_capacity** | installed capacity | `quantity` | MW | `entity_archive` | Wikipedia entity archive | 86% |
| **reference_capacity** | reference capacity | `quantity` | MW | `external_registry` | USGS Water Science School | 21% |

## Discovered Heavy Edges (CategoryNode → EntityNode)
---
### Edge #1: `edge_eb6ec0137aa2e6e5` (`non_numeric` / `candidate_funnel` / `candidate_funnel` / `unwrapped`)
- **Target EntityNode**: **Sir Adam Beck Station I** (`entity_d1c71f360c296a5e`)
- **Columns Used**: `country, continent` | **Source Kinds**: `wikipedia_article_text`
- **Tri-State Coverage**: satisfied=**1** | not_satisfied=**13** | insufficient_evidence=**0**
- **Machine Spec**: `country excludes United States AND continent == North America -> Sir Adam Beck Station I (LOO=[6, 9])`
- **Relation (NL)**: Among power plants that have held the record as the world's largest power station, the unique one whose country does not include United States and continent is North America.

#### Computation / Verification Summary
```json
{
  "type": "set_intersection",
  "is_numeric_edge": false,
  "total_candidates": 14,
  "satisfied_count": 1,
  "falsified_count": 13,
  "insufficient_count": 0,
  "leave_one_out_counts": [
    6,
    9
  ]
}
```

---
### Edge #2: `edge_35f79386a883e2ec` (`non_numeric` / `candidate_funnel` / `candidate_funnel` / `unwrapped`)
- **Target EntityNode**: **Three Gorges Dam** (`entity_1f715db0afd02b7c`)
- **Columns Used**: `country, continent` | **Source Kinds**: `wikipedia_article_text`
- **Tri-State Coverage**: satisfied=**1** | not_satisfied=**13** | insufficient_evidence=**0**
- **Machine Spec**: `country excludes Russia AND continent == Asia -> Three Gorges Dam (LOO=[3, 11])`
- **Relation (NL)**: Among power plants that have held the record as the world's largest power station, the unique one whose country does not include Russia and continent is Asia.

#### Computation / Verification Summary
```json
{
  "type": "set_intersection",
  "is_numeric_edge": false,
  "total_candidates": 14,
  "satisfied_count": 1,
  "falsified_count": 13,
  "insufficient_count": 0,
  "leave_one_out_counts": [
    3,
    11
  ]
}
```

---
### Edge #3: `edge_7677646dd63116dc` (`numeric` / `filtered_order_stat` / `computation_and_constraint` / `unwrapped`)
- **Target EntityNode**: **Itaipu Dam** (`entity_ee8e65dd5e6b06ef`)
- **Columns Used**: `country, opening_year` | **Source Kinds**: `wikipedia_article_text`
- **Tri-State Coverage**: satisfied=**1** | not_satisfied=**13** | insufficient_evidence=**0**
- **Machine Spec**: `[country excludes Russia] 2nd_highest(opening_year) -> Itaipu Dam (1984)`
- **Relation (NL)**: Among power plants that have held the record as the world's largest power station whose country does not include Russia, the one with the second-most-recent opening year.

#### Computation / Verification Summary
```json
{
  "type": "order_stat",
  "op": "2nd_highest",
  "scope_size": 11,
  "sorted_values": [
    [
      "Deptford Power Station",
      1891
    ],
    [
      "Edward Dean Adams Power Plant",
      1895
    ],
    [
      "Niagara Power Plant",
      1898
    ],
    [
      "Vemork",
      1911
    ],
    [
      "Lock and Dam No. 19",
      1913
    ],
    [
      "Sir Adam Beck Station I",
      1922
    ],
    [
      "Hoover Dam",
      1936
    ],
    [
      "Grand Coulee Dam",
      1942
    ],
    [
      "Guri Dam",
      1978
    ],
    [
      "Itaipu Dam",
      1984
    ],
    [
      "Three Gorges Dam",
      2003
    ]
  ],
  "selected_value": 1984
}
```

---
### Edge #4: `edge_ebb9b5b50a4373a5` (`numeric` / `distribution_anchored` / `computation_and_constraint` / `optional_wrapped`)
- **Target EntityNode**: **Hoover Dam** (`entity_50b4ed28b424c05e`)
- **Columns Used**: `country, opening_year` | **Source Kinds**: `wikipedia_article_text`
- **Tri-State Coverage**: satisfied=**1** | not_satisfied=**13** | insufficient_evidence=**0**
- **Machine Spec**: `[country excludes Russia] closest_to_mean(opening_year, ref=1933.91) -> Hoover Dam (1936)`
- **Relation (NL)**: Among power plants that have held the record as the world's largest power station whose country does not include Russia, the one whose opening year is closest to the group's average opening year.

#### Computation / Verification Summary
```json
{
  "type": "closest_to_mean",
  "scope_size": 11,
  "reference_stat": 1933.9091,
  "winner_value": 1936,
  "winner_abs_diff": 2.0909,
  "runner_up_abs_diff": 8.0909
}
```
