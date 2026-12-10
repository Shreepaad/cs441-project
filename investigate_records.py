
import requests
import pandas as pd

API = "https://datacatalog.cookcountyil.gov/resource/y282-6ig3.json"

def query(params):
    r = requests.get(API, params=params, timeout=180)
    r.raise_for_status()
    return r.json()

BASE = """
status = 'closed'
AND year BETWEEN 2021 AND 2025
AND mailed_tot IS NOT NULL
AND certified_tot IS NOT NULL
"""

# 1. Investigate the unusual 2024 case number
print("\n=== 2024 CASE: 17101350400000 ===")

case = query({
    "$select": """
        pin,year,case_no,subkey,hearing_type,appeal_type,
        mailed_tot,certified_tot,change,reason_code1
    """,
    "$where": "year = 2024 AND case_no = '17101350400000'",
    "$limit": 300
})

print(pd.DataFrame(case).to_string(index=False))

# 2. Determine which reason codes explain mismatches
print("\n=== MISMATCHES BY REASON CODE ===")

mismatch = query({
    "$select": """
        year,change,reason_code1,count(*) as records
    """,
    "$where": BASE + """
        AND (
            (change = 'no change' AND certified_tot < mailed_tot)
            OR
            (change = 'change' AND certified_tot >= mailed_tot)
        )
    """,
    "$group": "year,change,reason_code1",
    "$order": "year,change,reason_code1"
})

print(pd.DataFrame(mismatch).to_string(index=False))

# 3. Inspect a property with multiple cases
print("\n=== REPEATED PARCEL EXAMPLE ===")

parcel = query({
    "$select": """
        pin,year,case_no,subkey,hearing_type,appeal_type,
        mailed_tot,certified_tot,change,reason_code1
    """,
    "$where": "pin = '01012190031022' AND year = 2025",
    "$order": "case_no",
    "$limit": 50
})

print(pd.DataFrame(parcel).to_string(index=False))

# 4. Count the mismatch categories overall
print("\n=== OVERALL LABEL AGREEMENT ===")

agreement = query({
    "$select": """
        count(*) as total,
        count(case when change = 'change'
                   AND certified_tot < mailed_tot then 1 end)
                   as change_and_reduction,
        count(case when change = 'no change'
                   AND certified_tot >= mailed_tot then 1 end)
                   as no_change_and_no_reduction
    """,
    "$where": BASE
})

print(pd.DataFrame(agreement).to_string(index=False))

print("\nInvestigation complete.")

