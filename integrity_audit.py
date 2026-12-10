
import requests
import pandas as pd

API = "https://datacatalog.cookcountyil.gov/resource/y282-6ig3.json"

BASE_WHERE = """
status = 'closed'
AND year BETWEEN 2021 AND 2025
AND mailed_tot IS NOT NULL
AND certified_tot IS NOT NULL
"""

def query(params):
    response = requests.get(API, params=params, timeout=180)
    response.raise_for_status()
    return response.json()

# A. Check duplicate appeal records
print("\n===== A. DUPLICATE RECORDS =====")

duplicates = query({
    "$select": """
        pin,year,case_no,subkey,count(*) as occurrences
    """,
    "$where": BASE_WHERE,
    "$group": "pin,year,case_no,subkey",
    "$having": "count(*) > 1",
    "$limit": 50000
})

dup_df = pd.DataFrame(duplicates)

if len(dup_df):
    dup_df["occurrences"] = pd.to_numeric(
        dup_df["occurrences"]
    )
    print("Duplicate key groups:", len(dup_df))
    print("Rows represented:", dup_df["occurrences"].sum())
    print("Excess duplicate rows:",
          (dup_df["occurrences"] - 1).sum())
    print(dup_df.head(20).to_string(index=False))
    dup_df.to_csv("duplicate_records.csv", index=False)
else:
    print("No duplicate composite keys found.")

# B. Compare official change field with calculated labels
print("\n===== B. CHANGE FIELD DISTRIBUTION =====")

changes = query({
    "$select": "year,change,count(*) as records",
    "$where": BASE_WHERE,
    "$group": "year,change",
    "$order": "year,change"
})

print(pd.DataFrame(changes).to_string(index=False))

# C. Official says no change, but values indicate reduction
print("\n===== C. LABEL MISMATCH: NO CHANGE vs REDUCTION =====")

mismatch1 = query({
    "$select": "year,count(*) as mismatches",
    "$where": BASE_WHERE + """
        AND change = 'no change'
        AND certified_tot < mailed_tot
    """,
    "$group": "year",
    "$order": "year"
})

print(pd.DataFrame(mismatch1).to_string(index=False))

# D. Official says change, but values indicate no reduction
print("\n===== D. LABEL MISMATCH: CHANGE vs NO REDUCTION =====")

mismatch2 = query({
    "$select": "year,count(*) as mismatches",
    "$where": BASE_WHERE + """
        AND change = 'change'
        AND certified_tot >= mailed_tot
    """,
    "$group": "year",
    "$order": "year"
})

print(pd.DataFrame(mismatch2).to_string(index=False))

# E. Check the number of distinct cases and parcels
print("\n===== E. OBSERVATION GRANULARITY =====")

granularity = query({
    "$select": """
        year,
        count(*) as rows,
        count(distinct pin) as unique_parcels,
        count(distinct case_no) as unique_cases
    """,
    "$where": BASE_WHERE,
    "$group": "year",
    "$order": "year"
})

print(pd.DataFrame(granularity).to_string(index=False))

print("\n===== AUDIT COMPLETE =====")

