
import requests
import pandas as pd

API = "https://datacatalog.cookcountyil.gov/resource/y282-6ig3.json"

def query(params):
    r = requests.get(API, params=params, timeout=120)
    r.raise_for_status()
    return r.json()

# 1. Status and missing-value distribution
print("\n=== STATUS / MISSING VALUE AUDIT ===")

status_data = query({
    "$select": """
        year,
        status,
        count(*) as total,
        count(mailed_tot) as mailed_present,
        count(certified_tot) as certified_present
    """,
    "$group": "year,status",
    "$order": "year,status",
    "$limit": 500
})

status_df = pd.DataFrame(status_data)
print(status_df.to_string(index=False))
status_df.to_csv("status_audit.csv", index=False)

# 2. Closed cases with both assessment values
print("\n=== VALID CLOSED CASES BY YEAR ===")

valid = query({
    "$select": "year,count(*) as valid_cases",
    "$where": """
        status = 'closed'
        AND mailed_tot IS NOT NULL
        AND certified_tot IS NOT NULL
    """,
    "$group": "year",
    "$order": "year"
})

print(pd.DataFrame(valid).to_string(index=False))

# 3. Successful reductions among closed cases
print("\n=== CASES WITH REDUCTIONS ===")

reduced = query({
    "$select": "year,count(*) as reductions",
    "$where": """
        status = 'closed'
        AND mailed_tot IS NOT NULL
        AND certified_tot IS NOT NULL
        AND certified_tot < mailed_tot
    """,
    "$group": "year",
    "$order": "year"
})

print(pd.DataFrame(reduced).to_string(index=False))

# 4. Cases with no reduction
print("\n=== CASES WITHOUT REDUCTIONS ===")

no_reduction = query({
    "$select": "year,count(*) as no_reduction",
    "$where": """
        status = 'closed'
        AND mailed_tot IS NOT NULL
        AND certified_tot IS NOT NULL
        AND certified_tot >= mailed_tot
    """,
    "$group": "year",
    "$order": "year"
})

print(pd.DataFrame(no_reduction).to_string(index=False))

print("\nAudit complete.")

