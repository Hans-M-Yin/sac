# Universal Blind Recoverability Audit Report

- **`Entity → Category` Blind Set-Recovery Gate**: **7/7 passed** (rejected target-set leaks=**0**)
- **`Category → Entity` Dual Blind Gate**: **4/16 passed both** (blind anonymity leaks=**0**, closed-book memory shortcuts=**12**)

## 1. `Entity → Category` Blind Set-Recovery Results
| ID | Start Entity | Real Category | Blind Guess | Missing DoF | Verdict |
| --- | --- | --- | --- | --- | --- |
| `e2c_pp_1` | Hoover Dam | Largest power stations: Timeline of the largest power plants in the world | Timeline of the largest power stations in the world by generating capacity | none | **✅ PASS** |
| `e2c_cannes_1` | 2025 Cannes Film Festival | 2025 Cannes Film Festival: In Competition | - | edition year | **✅ PASS** |
| `e2c_cannes_2` | The Secret Agent | 2025 Cannes Film Festival: In Competition | - | edition year | **✅ PASS** |
| `e2c_cannes_3` | The Phoenician Scheme | 2025 Cannes Film Festival: In Competition | - | edition year | **✅ PASS** |
| `e2c_wc26_1` | Mexico | 2026 FIFA World Cup squads: Mexico | - | country/team | **✅ PASS** |
| `e2c_wc26_2` | Raúl Jiménez | 2026 FIFA World Cup squads: Mexico | - | country/team | **✅ PASS** |
| `e2c_wc26_3` | Guillermo Ochoa | 2026 FIFA World Cup squads: Mexico | - | country/team | **✅ PASS** |

## 2. `Category → Entity` Dual Blind Audit Results (Test A: Anonymity | Test B: Closed-Book)
| ID | Category | Style | Gold Entity | Test A Blind Guess (Set / Ent) | Test B Closed-Book Guess (Conf) | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| `he_pp_1` | Largest power stations: Timeline of the largest power plants in the world | `multivalue_set_property` | **Itaipu Dam** | - / - | Itaipu Dam (high) | **❌ solved_closed_book** |
| `he_pp_2` | Largest power stations: Timeline of the largest power plants in the world | `cross_border_locality_intersection` | **Sir Adam Beck Station I** | - / - | Sir Adam Beck Hydroelectric Generating Stations (medium) | **❌ solved_closed_book** |
| `he_pp_3` | Largest power stations: Timeline of the largest power plants in the world | `derived_construction_duration` | **Krasnoyarsk Dam** | - / - | Krasnoyarsk Dam (medium) | **❌ solved_closed_book** |
| `he_pp_4` | Largest power stations: Timeline of the largest power plants in the world | `distribution_anchored_opening_year` | **Volga Hydroelectric Station** | - / - | Volga Hydroelectric Station (low) | **❌ solved_closed_book** |
| `he_cannes_1` | 2025 Cannes Film Festival: In Competition | `dominant_language_intersection` | **Nouvelle Vague** | - / - | Nouvelle Vague (high) | **❌ solved_closed_book** |
| `he_cannes_2` | 2025 Cannes Film Festival: In Competition | `multivalue_set_property` | **Sound of Falling** | - / - | Romería (medium) | **✅ PASS** |
| `he_cannes_3` | 2025 Cannes Film Festival: In Competition | `distribution_anchored` | **Die My Love** | - / - | Renoir (medium) | **✅ PASS** |
| `he_cannes_4` | 2025 Cannes Film Festival: In Competition | `maximum_adjacent_gap` | **Eddington** | - / - | Eddington (medium) | **❌ solved_closed_book** |
| `he_wc26_v2_1` | 2026 FIFA World Cup squads: Mexico | `intra_set_join` | **Julián Quiñones** | - / - | Julián Quiñones (medium) | **❌ solved_closed_book** |
| `he_wc26_v2_2` | 2026 FIFA World Cup squads: Mexico | `implicit_frequency_intersection` | **Alexis Vega** | - / - | Alexis Vega (low) | **❌ solved_closed_book** |
| `he_wc26_v2_3` | 2026 FIFA World Cup squads: Mexico | `maximum_adjacent_gap` | **Raúl Jiménez** | - / - | Raúl Jiménez (medium) | **❌ solved_closed_book** |
| `he_wc26_v2_4` | 2026 FIFA World Cup squads: Mexico | `distribution_anchored` | **Roberto Alvarado** | - / - | Johan Vásquez (low) | **✅ PASS** |
| `he_wc26_v3_1` | 2026 FIFA World Cup squads: Mexico | `semantic_intra_set_network` | **Jorge Sánchez** | - / - | Jorge Sánchez (medium) | **❌ solved_closed_book** |
| `he_wc26_v3_2` | 2026 FIFA World Cup squads: Mexico | `semantic_profile_contrast` | **Brian Gutiérrez** | - / Julián Araujo | Richard Ledezma (medium) | **✅ PASS** |
| `he_wc26_v3_3` | 2026 FIFA World Cup squads: Mexico | `semantic_intra_set_network` | **Raúl Jiménez** | - / - | Raúl Jiménez (low) | **❌ solved_closed_book** |
| `he_wc26_v3_4` | 2026 FIFA World Cup squads: Mexico | `shared_birthday_age_order` | **Orbelín Pineda** | - / - | Orbelín Pineda (medium) | **❌ solved_closed_book** |
