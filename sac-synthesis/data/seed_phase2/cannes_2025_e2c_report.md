# Entity → Category Relation Report: 2025 Cannes Film Festival: In Competition

- **CategoryNode**: `category_d930397c52524b08`
- **Proposed E2C Edges**: **5** | **Verified & Accepted**: **5**

## Verified `Entity → Category` Edges (Natural & Endpoint-Anonymous)
1. **2025 Cannes Film Festival** (`anchor_defines_set`) ──▶ `2025 Cannes Film Festival: In Competition`
   - **Anonymous Relation**: All feature films selected for this event’s main competition to vie for the Palme d’Or.
   - **Boundary Note**: Includes the entire main competition and excludes parallel sections and out-of-competition screenings.
2. **The Secret Agent** (`member_lifts_to_set`) ──▶ `2025 Cannes Film Festival: In Competition`
   - **Anonymous Relation**: The complete lineup of feature films competing for the Palme d’Or in the same edition as this film.
   - **Boundary Note**: The film’s participation determines the edition and the prize identifies the main competition.
3. **The Phoenician Scheme** (`member_lifts_to_set`) ──▶ `2025 Cannes Film Festival: In Competition`
   - **Anonymous Relation**: All feature films that shared this film’s place in the main competition for the Palme d’Or that year.
   - **Boundary Note**: Covers every competing feature in the same edition, including this film.
4. **Die My Love** (`member_lifts_to_set`) ──▶ `2025 Cannes Film Festival: In Competition`
   - **Anonymous Relation**: The full slate of features vying for the Palme d’Or at the edition where this film competed.
   - **Boundary Note**: Restricted to the feature-length main competition at the edition identified by this film.
5. **Resurrection** (`member_lifts_to_set`) ──▶ `2025 Cannes Film Festival: In Competition`
   - **Anonymous Relation**: Every feature selected for the same main competition in which this film contended for the Palme d’Or.
   - **Boundary Note**: The shared competition fixes both the festival edition and the relevant selection.

## Sample Composed 2-Hop Paths (19 total)
- **2025 Cannes Film Festival** ──[All feature films selected for this event’s main competition to vie for the Palme d’Or.]──▶ `2025 Cannes Film Festival: In Competition` ──[Within this set, the unique member whose dialogue includes both of the languages tied for the greatest number of appearances across members.]──▶ **Nouvelle Vague**
- **2025 Cannes Film Festival** ──[All feature films selected for this event’s main competition to vie for the Palme d’Or.]──▶ `2025 Cannes Film Festival: In Competition` ──[Within this set, the unique member produced by a single country whose dialogue spans multiple languages.]──▶ **Sound of Falling**
- **2025 Cannes Film Festival** ──[All feature films selected for this event’s main competition to vie for the Palme d’Or.]──▶ `2025 Cannes Film Festival: In Competition` ──[Among members of this set, the one whose running time is closest to the arithmetic mean running time of the entire set.]──▶ **Die My Love**
- **2025 Cannes Film Festival** ──[All feature films selected for this event’s main competition to vie for the Palme d’Or.]──▶ `2025 Cannes Film Festival: In Competition` ──[Among members of this set, the one whose running time exceeds the next shorter running time in the set by the largest margin.]──▶ **Eddington**
- **The Secret Agent** ──[The complete lineup of feature films competing for the Palme d’Or in the same edition as this film.]──▶ `2025 Cannes Film Festival: In Competition` ──[Within this set, the unique member whose dialogue includes both of the languages tied for the greatest number of appearances across members.]──▶ **Nouvelle Vague**
- **The Secret Agent** ──[The complete lineup of feature films competing for the Palme d’Or in the same edition as this film.]──▶ `2025 Cannes Film Festival: In Competition` ──[Within this set, the unique member produced by a single country whose dialogue spans multiple languages.]──▶ **Sound of Falling**
