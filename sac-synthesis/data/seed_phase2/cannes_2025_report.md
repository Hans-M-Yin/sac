# Few-Shot Open Heavy-Edge & Bidirectional Graph Report: 2025 Cannes Film Festival: In Competition

- **CategoryNode**: `category_d930397c52524b08` | Natural Set Phrase (metadata only): *the films competing for the Palme d’Or at the 2025 Cannes Film Festival*
- **Proposed Edges**: **4** | **Verified & Accepted**: **4** (non_numeric=**2**, numeric=**2**)
- **Entity → Category Inbound Edges**: **5** | **Valid Leak-Free 2-Hop Paths (`E0 → C → E2`)**: **19**

## Construction-Trace Coding Pre-Review
- Shell commands: **5** | Python commands: **3** | Web searches: **0**
- Detected programmatic verification ops: `batch_corpus_loop, regex_or_text_parsing, grouping_or_counter, sorting_or_ranking, math_or_statistics`

### Sample Agent Verification Script (Pre-Review)
```bash
"C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe" -NoProfile -Command "@'
import json,re,collections,pathlib
rows=json.load(open('infobox_summary.json',encoding='utf8'))
L=[];R=[];C=[];Q=[]
for x in rows:
 d=x['local_doc_ids'][0]
 t=pathlib.Path('corpus',d+'.txt').read_text(encoding='utf8')
 m=re.search(r'Running time: (\\d+) minutes\\n- (Countr(?:y|ies): (.+)\\n- (Languages?: (.+)))',t)
 r,b,c,a,l=m.groups()
 langs=re.findall(r'Egyptian Arabic|Low German|[A-Z][a-z]+',l)
 countries=re.findall(r'United (?:States|Kingdom)|[A-Z][a-z]+',c)
 assert ''.join(langs).replace(' ','')==l.r
```

## Verified `Category → Entity` Heavy Edges (Endpoint-Anonymous)
---
### Heavy Edge #1: `edge_af644129b53c4627` (`dominant_language_intersection` / `non_numeric` / `candidate_funnel`)
- **Target EntityNode**: **Nouvelle Vague** (`entity_e80ee71b299cd1e2`)
- **Tri-State Coverage**: satisfied=**1** | not_satisfied=**21** | insufficient=**0**
- **Anonymous Relation (`Edge.relation`)**: Within this set, the unique member whose dialogue includes both of the languages tied for the greatest number of appearances across members.
- **Coding Pre-Review Rationale**: A solver must normalize multilingual credits, count distinct members per language, identify the tied leaders and intersect their membership sets.
- **Agent Verification Summary**: Python parsed the language fields of all 22 articles, preserving compound language names and separating concatenated names. French and English each occur in seven members. Only src_011 contains both. Assertions confirmed one satisfied, 21 not_satisfied, zero insufficient_evidence and exact source matches for all 22 quotes.

---
### Heavy Edge #2: `edge_a95a9541e9c22f16` (`multivalue_set_property` / `non_numeric` / `structured_artifact_slice`)
- **Target EntityNode**: **Sound of Falling** (`entity_ec8a146445b1c8ae`)
- **Tri-State Coverage**: satisfied=**1** | not_satisfied=**21** | insufficient=**0**
- **Anonymous Relation (`Edge.relation`)**: Within this set, the unique member produced by a single country whose dialogue spans multiple languages.
- **Coding Pre-Review Rationale**: The solver must independently normalize production-country and language lists across every member, preserve multiword names and intersect two categorical conditions.
- **Agent Verification Summary**: Python parsed country and language lists from all 22 articles and tested for exactly one production country and multiple distinct languages. German and Low German were treated as separate credited languages. Three members had one production country, and only src_019 was multilingual. Assertions confirmed one satisfied, 21 not_satisfied, zero insufficient_evidence and all 22 exact quotes.

---
### Heavy Edge #3: `edge_7a30db2ee126ca81` (`distribution_anchored` / `numeric` / `computation_and_constraint`)
- **Target EntityNode**: **Die My Love** (`entity_7b53b72cb2fafbb8`)
- **Tri-State Coverage**: satisfied=**1** | not_satisfied=**21** | insufficient=**0**
- **Anonymous Relation (`Edge.relation`)**: Among members of this set, the one whose running time is closest to the arithmetic mean running time of the entire set.
- **Coding Pre-Review Rationale**: The mean depends on complete retrieval of all running times. A script can normalize units, preserve repeated values and compare exact distances without rounding errors.
- **Agent Verification Summary**: Python extracted 22 running times totaling 2714 minutes. The mean is 1357/11 minutes. Minimizing abs(22 * runtime - 2714) gave a unique minimum of 96 for src_003. Assertions confirmed one satisfied, 21 not_satisfied, zero insufficient_evidence and 22 exact quotes of at least 12 characters.

---
### Heavy Edge #4: `edge_06e1f2a7efe95419` (`maximum_adjacent_gap` / `numeric` / `computation_and_constraint`)
- **Target EntityNode**: **Eddington** (`entity_ac837c8d4afde238`)
- **Tri-State Coverage**: satisfied=**1** | not_satisfied=**21** | insufficient=**0**
- **Anonymous Relation (`Edge.relation`)**: Among members of this set, the one whose running time exceeds the next shorter running time in the set by the largest margin.
- **Coding Pre-Review Rationale**: The relation requires reconstructing the full running-time distribution, resolving ties and computing differences between consecutive distinct durations before identifying the upper endpoint of the largest gap.
- **Agent Verification Summary**: Python found the greatest strictly shorter duration for each of the 22 members and subtracted it from that member's duration. The shortest member was assigned zero for comparison. The unique maximum was 149 minus 133, or 16 minutes, for src_005. Assertions confirmed one satisfied, 21 not_satisfied, zero insufficient_evidence and 22 exact source quotes.

## Verified `Entity → Category` Inbound Edges (Endpoint-Anonymous)
- **2025 Cannes Film Festival** (`anchor_defines_set`) ──▶ `2025 Cannes Film Festival: In Competition`: *All entries in the In Competition lineup of this festival.*
- **The Secret Agent** (`member_lifts_to_set`) ──▶ `2025 Cannes Film Festival: In Competition`: *The closed group of the films competing for the Palme d’Or at the 2025 Cannes Film Festival to which this member belongs.*
- **The Phoenician Scheme** (`member_lifts_to_set`) ──▶ `2025 Cannes Film Festival: In Competition`: *The closed group of the films competing for the Palme d’Or at the 2025 Cannes Film Festival to which this member belongs.*
- **Die My Love** (`member_lifts_to_set`) ──▶ `2025 Cannes Film Festival: In Competition`: *The closed group of the films competing for the Palme d’Or at the 2025 Cannes Film Festival to which this member belongs.*
- **Resurrection** (`member_lifts_to_set`) ──▶ `2025 Cannes Film Festival: In Competition`: *The closed group of the films competing for the Palme d’Or at the 2025 Cannes Film Festival to which this member belongs.*

## Sample Leak-Free 2-Hop Paths (`Entity₀ → Category → Entity₂`)
- **2025 Cannes Film Festival** ──[All entries in the In Competition lineup of this festival.]──▶ `2025 Cannes Film Festival: In Competition` ──[Within this set, the unique member whose dialogue includes both of the languages tied for the greatest number of appearances across members.]──▶ **Nouvelle Vague**
- **2025 Cannes Film Festival** ──[All entries in the In Competition lineup of this festival.]──▶ `2025 Cannes Film Festival: In Competition` ──[Within this set, the unique member produced by a single country whose dialogue spans multiple languages.]──▶ **Sound of Falling**
- **2025 Cannes Film Festival** ──[All entries in the In Competition lineup of this festival.]──▶ `2025 Cannes Film Festival: In Competition` ──[Among members of this set, the one whose running time is closest to the arithmetic mean running time of the entire set.]──▶ **Die My Love**
- **2025 Cannes Film Festival** ──[All entries in the In Competition lineup of this festival.]──▶ `2025 Cannes Film Festival: In Competition` ──[Among members of this set, the one whose running time exceeds the next shorter running time in the set by the largest margin.]──▶ **Eddington**
- **The Secret Agent** ──[The closed group of the films competing for the Palme d’Or at the 2025 Cannes Film Festival to which this member belongs.]──▶ `2025 Cannes Film Festival: In Competition` ──[Within this set, the unique member whose dialogue includes both of the languages tied for the greatest number of appearances across members.]──▶ **Nouvelle Vague**
- **The Secret Agent** ──[The closed group of the films competing for the Palme d’Or at the 2025 Cannes Film Festival to which this member belongs.]──▶ `2025 Cannes Film Festival: In Competition` ──[Within this set, the unique member produced by a single country whose dialogue spans multiple languages.]──▶ **Sound of Falling**
