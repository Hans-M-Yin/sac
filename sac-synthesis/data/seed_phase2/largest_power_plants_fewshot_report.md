# Few-Shot Open Heavy-Edge & Bidirectional Graph Report: Largest power stations: Timeline of the largest power plants in the world

- **CategoryNode**: `category_d67a72d8b821d393` | Natural Set Phrase (metadata only): *power stations that have held the world record for generating capacity*
- **Proposed Edges**: **4** | **Verified & Accepted**: **4** (non_numeric=**2**, numeric=**2**)
- **Entity → Category Inbound Edges**: **4** | **Valid Leak-Free 2-Hop Paths (`E0 → C → E2`)**: **16**

## Construction-Trace Coding Pre-Review
- Shell commands: **6** | Python commands: **5** | Web searches: **0**
- Detected programmatic verification ops: `batch_corpus_loop, regex_or_text_parsing, sorting_or_ranking, math_or_statistics`

### Sample Agent Verification Script (Pre-Review)
```bash
"C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe" -Command "@'
import json,re,pathlib,statistics
rows=json.load(open('infobox_summary.json',encoding='utf8'))
loc=['Country: England','Niagara Falls, New York','Niagara Falls, New York','Telemark county, Norway','Hamilton, Illinois / Keokuk, Iowa','Niagara Falls, Ontario','Nevada/Mohave County, Arizona, U.S.','Country: United States','Volga, Russia','Bratsk, Russia','Divnogorsk, Russia','Bolívar State, Venezuela','Country: Brazil; Paraguay','Country: China']
countries='UK US US NO US CA US US RU RU RU VE BR;PY CN'.split()
dates={}

```

## Verified `Category → Entity` Heavy Edges (Endpoint-Anonymous)
---
### Heavy Edge #1: `edge_fa850ebb7dfde283` (`multivalue_set_property` / `non_numeric` / `candidate_funnel`)
- **Target EntityNode**: **Itaipu Dam** (`entity_ee8e65dd5e6b06ef`)
- **Tri-State Coverage**: satisfied=**1** | not_satisfied=**13** | insufficient=**0**
- **Anonymous Relation (`Edge.relation`)**: Within this set, the unique member whose physical location spans more than one sovereign country.
- **Coding Pre-Review Rationale**: Solving this requires normalizing country names, resolving subnational locations and distinguishing international boundaries from boundaries between subdivisions of the same country.
- **Agent Verification Summary**: Python checked location excerpts against all 14 archived documents, normalized their sovereign-country assignments and selected records with multiple countries. Exactly one satisfied the predicate, 13 failed and none lacked evidence. All quoted excerpts passed exact substring and minimum-length checks.

---
### Heavy Edge #2: `edge_f56878f3be20ae5c` (`cross_border_locality_intersection` / `non_numeric` / `candidate_funnel`)
- **Target EntityNode**: **Sir Adam Beck Station I** (`entity_d1c71f360c296a5e`)
- **Tri-State Coverage**: satisfied=**1** | not_satisfied=**13** | insufficient=**0**
- **Anonymous Relation (`Edge.relation`)**: Within this set, the unique member whose listed city shares its name with the listed city of two other members, both located in a different country from it.
- **Coding Pre-Review Rationale**: A solver must extract locality names from heterogeneous location descriptions, normalize national jurisdictions, group homonymous cities and compare each member with the other members of its locality group.
- **Agent Verification Summary**: Python extracted the first infobox location or the lead locality when unavailable, split location components, and compared matching components across normalized countries. Only one member had two foreign matches. The reverse matches each numbered one. All 14 verdicts were determinate, and every quote was checked verbatim against its document.

---
### Heavy Edge #3: `edge_34ae55729929bd3e` (`derived_construction_duration` / `numeric` / `computation_and_constraint`)
- **Target EntityNode**: **Krasnoyarsk Dam** (`entity_626b7311a8de4285`)
- **Tri-State Coverage**: satisfied=**1** | not_satisfied=**13** | insufficient=**0**
- **Anonymous Relation (`Edge.relation`)**: Among members of this set whose encyclopedia infoboxes explicitly list both a construction start date and an opening date, the one with the longest interval measured by subtracting the construction start year from the opening year.
- **Coding Pre-Review Rationale**: The calculation requires identifying comparable fields, parsing multiple date formats, excluding records without the specified field pair, computing elapsed calendar years and checking the maximum for ties.
- **Agent Verification Summary**: Python extracted the first four-digit year from each Construction began and Opening date field pair. Nine records qualified and five failed the explicit field requirement. The differences were 3, 5, 9, 11, 13, 16, 15, 13 and 9 years. Assertions confirmed one maximum, 13 negative verdicts, zero unresolved records and exact quote containment for all 14 documents.

---
### Heavy Edge #4: `edge_5ac556edd60ea18f` (`distribution_anchored_opening_year` / `numeric` / `computation_and_constraint`)
- **Target EntityNode**: **Volga Hydroelectric Station** (`entity_14d2b91ebdb4727d`)
- **Tri-State Coverage**: satisfied=**1** | not_satisfied=**13** | insufficient=**0**
- **Anonymous Relation (`Edge.relation`)**: Among members of this set whose encyclopedia infoboxes explicitly list both a construction start date and an opening date, the one whose opening year is closest to the arithmetic mean opening year of those qualifying members.
- **Coding Pre-Review Rationale**: The answer depends on the distribution of the entire eligible cohort. A solver must extract consistently defined dates, calculate an unrounded mean, compare absolute deviations and establish that the minimum is unique.
- **Agent Verification Summary**: Python identified nine qualifying records and computed their mean opening year as 1961.7777777777778. It minimized absolute deviations before rounding. The unique minimum was 0.7777777777778 years. Assertions confirmed exactly one satisfied verdict, 13 negative verdicts, zero insufficient-evidence verdicts and exact substring matches for every quote.

## Verified `Entity → Category` Inbound Edges (Endpoint-Anonymous)
- **Hoover Dam** (`member_lifts_to_set`) ──▶ `Largest power stations: Timeline of the largest power plants in the world`: *The closed group of power stations that have held the world record for generating capacity to which this member belongs.*
- **Grand Coulee Dam** (`member_lifts_to_set`) ──▶ `Largest power stations: Timeline of the largest power plants in the world`: *The closed group of power stations that have held the world record for generating capacity to which this member belongs.*
- **Three Gorges Dam** (`member_lifts_to_set`) ──▶ `Largest power stations: Timeline of the largest power plants in the world`: *The closed group of power stations that have held the world record for generating capacity to which this member belongs.*
- **Deptford Power Station** (`member_lifts_to_set`) ──▶ `Largest power stations: Timeline of the largest power plants in the world`: *The closed group of power stations that have held the world record for generating capacity to which this member belongs.*

## Sample Leak-Free 2-Hop Paths (`Entity₀ → Category → Entity₂`)
- **Hoover Dam** ──[The closed group of power stations that have held the world record for generating capacity to which this member belongs.]──▶ `Largest power stations: Timeline of the largest power plants in the world` ──[Within this set, the unique member whose physical location spans more than one sovereign country.]──▶ **Itaipu Dam**
- **Hoover Dam** ──[The closed group of power stations that have held the world record for generating capacity to which this member belongs.]──▶ `Largest power stations: Timeline of the largest power plants in the world` ──[Within this set, the unique member whose listed city shares its name with the listed city of two other members, both located in a different country from it.]──▶ **Sir Adam Beck Station I**
- **Hoover Dam** ──[The closed group of power stations that have held the world record for generating capacity to which this member belongs.]──▶ `Largest power stations: Timeline of the largest power plants in the world` ──[Among members of this set whose encyclopedia infoboxes explicitly list both a construction start date and an opening date, the one with the longest interval measured by subtracting the construction start year from the opening year.]──▶ **Krasnoyarsk Dam**
- **Hoover Dam** ──[The closed group of power stations that have held the world record for generating capacity to which this member belongs.]──▶ `Largest power stations: Timeline of the largest power plants in the world` ──[Among members of this set whose encyclopedia infoboxes explicitly list both a construction start date and an opening date, the one whose opening year is closest to the arithmetic mean opening year of those qualifying members.]──▶ **Volga Hydroelectric Station**
- **Grand Coulee Dam** ──[The closed group of power stations that have held the world record for generating capacity to which this member belongs.]──▶ `Largest power stations: Timeline of the largest power plants in the world` ──[Within this set, the unique member whose physical location spans more than one sovereign country.]──▶ **Itaipu Dam**
- **Grand Coulee Dam** ──[The closed group of power stations that have held the world record for generating capacity to which this member belongs.]──▶ `Largest power stations: Timeline of the largest power plants in the world` ──[Within this set, the unique member whose listed city shares its name with the listed city of two other members, both located in a different country from it.]──▶ **Sir Adam Beck Station I**
