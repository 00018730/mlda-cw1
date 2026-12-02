"""Human-readable labels for HMDA coded fields (from the FFIEC public data dictionary)."""

TARGET = "denied"  # 1 = application denied, 0 = loan originated

LOAN_TYPE = {1: "Conventional", 2: "FHA", 3: "VA", 4: "USDA/RHS"}
LOAN_PURPOSE = {1: "Home purchase", 2: "Home improvement", 31: "Refinancing",
                32: "Cash-out refinancing", 4: "Other purpose"}
LIEN_STATUS = {1: "First lien", 2: "Subordinate lien"}
OCCUPANCY = {1: "Principal residence", 2: "Second residence", 3: "Investment property"}
AUS = {1: "DU (Fannie Mae)", 2: "LP (Freddie Mac)", 3: "TOTAL (FHA)", 4: "GUS (USDA)",
       5: "Other", 6: "Not applicable", 7: "Internal proprietary", 1111: "Exempt"}
CREDIT_SCORE_TYPE = {1: "Equifax Beacon 5.0", 2: "Experian Fair Isaac", 3: "FICO Risk II",
                     4: "VantageScore 2.0", 5: "VantageScore 3.0", 6: "More than one model",
                     7: "Other", 8: "Not applicable", 9: "No co-applicant",
                     11: "FICO 9", 12: "FICO 10", 13: "FICO 10T", 14: "VantageScore 4.0",
                     15: "Other (2024 codes)", 1111: "Exempt"}

# Debt-to-income is reported in buckets below 36% and above 49%, exact % between.
DTI_ORDER = ["<20%", "20%-<30%", "30%-<36%", "36-49%", "50%-60%", ">60%"]
