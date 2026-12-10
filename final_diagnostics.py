
import requests
import pandas as pd

API = "https://datacatalog.cookcountyil.gov/resource/y282-6ig3.json"

BASE = """
status = 'closed'
AND year BETWEEN 2021 AND 2025
AND mailed_tot IS NOT NULL
AND certified_tot IS NOT NULL
"""

def query(params):
    r = requests.get(API, params=params, timeout=180)
    r.raise_for_status()
    return r.json()

# 1. Multiple rows for the same property and tax year
print("\n=== REPEATED PARCEL-YEAR RECORDS ===")

repeated = query({
    "$select": "pin,year,count(*) as rows,count(distinct case_no) as cases,count(distinct subkey) as subkeys",
    "$where": BASE,
    "$group": "pin,year",
    "$having": "count(*) > 1",
    "$limit": 1000
})

df = pd.DataFrame(repeated)
print("Repeated parcel-year groups:", len(df))
print(df.head(20).to_string(index=False))
df.to_csv("repeated_parcels.csv", index=False)

# 2. Case numbers associated with multiple properties
print("\n=== CASE NUMBERS ASSOCIATED WITH MULTIPLE PINS ===")

shared = query({
    "$select": "year,case_no,count(*) as rows,count(distinct pin) as pins",
    "$where": BASE,
    "$group": "year,case_no",
    "$having": "count(distinct pin) > 1",
    "$limit": 1000
})

shared_df = pd.DataFrame(shared)
print("Shared case-number groups:", len(shared_df))
print(shared_df.head(20).to_string(index=False))
shared_df.to_csv("shared_cases.csv", index=False)

# 3. Inspect records where official and calculated outcomes disagree
print("\n=== OUTCOME MISMATCH EXAMPLES ===")

mismatch_where = BASE + """
AND (
    (change = 'no change' AND certified_tot < mailed_tot)
    OR
    (change = 'change' AND certified_tot >= mailed_tot)
)
"""

mismatches = query({
    "$select": "pin,year,case_no,subkey,change,mailed_tot,certified_tot,certified_tot-mailed_tot as difference,reason_code1,reason_desc1",
    "$where": mismatch_where,
    "$order": "year",
    "$limit": 100
})

mismatch_df = pd.DataFrame(mismatches)
print(mismatch_df.to_string(index=False))
mismatch_df.to_csv("outcome_mismatches.csv", index=False)

# 4. Inspect all distinct change categories
print("\n=== ALL CHANGE CATEGORIES ===")

categories = query({
    "$select": "change,count(*) as records",
    "$where": BASE,
    "$group": "change",
    "$order": "records DESC"
})

print(pd.DataFrame(categories).to_string(index=False))

print("\nDiagnostics complete.")

