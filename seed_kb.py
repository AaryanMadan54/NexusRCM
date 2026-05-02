"""
NexusRCM — Knowledge Base Seeder
Seeds MongoDB Atlas with payer rules + prior auth policies.
Run once before starting the app: python seed_kb.py
"""
import os
from dotenv import load_dotenv
from pymongo import MongoClient
from pymongo.server_api import ServerApi
from langchain_voyageai import VoyageAIEmbeddings
from langchain_mongodb import MongoDBAtlasVectorSearch
from langchain_core.documents import Document

load_dotenv()

MONGO_URI = os.getenv("MONGO_URI")
if not MONGO_URI:
    raise EnvironmentError("MONGO_URI is not set. Add it to your .env file.")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", os.getenv("GEMINI_API_KEY"))

# ── Payer + Clinical Rules ──────────────────────────────────────────────────
KNOWLEDGE_BASE = [
    # ── Aetna Rules ──────────────────────────────────────────────────────────
    Document(
        page_content=(
            "Aetna Policy (Neurology): Migraine treatment with Sumatriptan (50mg) "
            "requires ICD-10 code G43.909 (Migraine, unspecified, not intractable, "
            "without status migrainosus). Prior auth is NOT required for doses under 100mg. "
            "CPT code 99213 applies for outpatient follow-up."
        ),
        metadata={"payer": "Aetna", "category": "neurology", "requires_prior_auth": False},
    ),
    Document(
        page_content=(
            "Aetna Policy (Cardiology): Echocardiogram (CPT 93306) requires prior "
            "authorization for outpatient settings. Diagnosis must include ICD-10 I50.9 "
            "(Heart failure, unspecified) or I48.91 (Atrial fibrillation). "
            "Submit PA via Aetna NaviMedix portal at least 72 hours in advance."
        ),
        metadata={"payer": "Aetna", "category": "cardiology", "requires_prior_auth": True},
    ),
    Document(
        page_content=(
            "Aetna Policy (Mental Health): Initial psychiatric evaluation (CPT 90791) "
            "does not require prior auth for in-network providers. "
            "Ongoing therapy sessions (CPT 90837, 60 min) require authorization after "
            "the 10th session. ICD-10 F32.1 (Major depressive disorder, moderate) accepted."
        ),
        metadata={"payer": "Aetna", "category": "mental_health", "requires_prior_auth": False},
    ),

    # ── UnitedHealth Rules ────────────────────────────────────────────────────
    Document(
        page_content=(
            "UnitedHealth Policy (Orthopedics): MRI of the knee (CPT 73721) requires "
            "prior authorization. ICD-10 M23.200 (Derangement of meniscus, unspecified) "
            "must be documented. PA turnaround is 3-5 business days. "
            "Expedited review (24h) available for acute injuries."
        ),
        metadata={"payer": "UnitedHealth", "category": "orthopedics", "requires_prior_auth": True},
    ),
    Document(
        page_content=(
            "UnitedHealth Policy (Oncology): Chemotherapy administration (CPT 96413) "
            "requires PA. Diagnosis code C34.10 (Malignant neoplasm of upper lobe, "
            "unspecified bronchus or lung) must accompany the claim. "
            "Step therapy waiver available if patient has documented contraindications."
        ),
        metadata={"payer": "UnitedHealth", "category": "oncology", "requires_prior_auth": True},
    ),

    # ── BlueCross BlueShield Rules ────────────────────────────────────────────
    Document(
        page_content=(
            "BCBS Policy (Emergency): All ER visits (CPT 99283-99285) are covered without "
            "prior authorization. Post-stabilization care requires notification within 24 hours. "
            "ICD-10 coding must reflect the presenting emergency complaint, not chronic conditions."
        ),
        metadata={"payer": "BCBS", "category": "emergency", "requires_prior_auth": False},
    ),
    Document(
        page_content=(
            "BCBS Policy (Diabetes): Continuous Glucose Monitor (CGM) devices covered under "
            "DME benefit. ICD-10 E11.9 (Type 2 DM without complications) or E10.9 (Type 1 DM) "
            "required. HCPCS code A9278 for CGM sensors. PA required for insulin pumps (A9274)."
        ),
        metadata={"payer": "BCBS", "category": "endocrinology", "requires_prior_auth": False},
    ),

    # ── General Billing Rules ────────────────────────────────────────────────
    Document(
        page_content=(
            "General Billing Rule: All claims must include a primary diagnosis (ICD-10) code "
            "in the first position. Secondary and tertiary codes support medical necessity. "
            "Modifier -25 required when billing E&M with a procedure on the same day. "
            "Claims submitted without NPI will be rejected."
        ),
        metadata={"payer": "All", "category": "billing_rules"},
    ),
    Document(
        page_content=(
            "General Billing Rule (Timely Filing): Aetna requires claims within 90 days of "
            "service. UnitedHealth allows 180 days. BCBS allows 365 days. "
            "Late claims will be denied; timely filing appeals require proof of original submission."
        ),
        metadata={"payer": "All", "category": "timely_filing"},
    ),
    Document(
        page_content=(
            "Documentation Requirement: All controlled substance prescriptions must include "
            "the prescribing physician's DEA number on the claim. "
            "Missing documentation will result in claim denial code CO-4 (Inconsistent with "
            "modifier, procedure code, or revenue code). Resubmit with corrected documentation."
        ),
        metadata={"payer": "All", "category": "documentation"},
    ),

    # ── Denial + Appeal Rules ────────────────────────────────────────────────
    Document(
        page_content=(
            "Denial Code CO-11: Diagnosis inconsistent with the procedure. "
            "Resolution: Verify ICD-10 maps correctly to CPT. If diagnosis supports the "
            "procedure clinically, submit a corrected claim with an updated diagnosis code. "
            "Medical records may be required to support medical necessity on appeal."
        ),
        metadata={"payer": "All", "category": "denials"},
    ),
    Document(
        page_content=(
            "Denial Code CO-97: The benefit for this service is included in the payment "
            "for another service. Resolution: Check if a bundling edit applies (CCI edits). "
            "If services are distinct, append modifier -59 (Distinct Procedural Service) "
            "and resubmit with clinical notes."
        ),
        metadata={"payer": "All", "category": "denials"},
    ),
]


def seed(clear_first: bool = True):
    print("🔗 Connecting to MongoDB Atlas...")
    client = MongoClient(MONGO_URI, server_api=ServerApi("1"))
    collection = client["NexusRCM"]["knowledge_base"]

    if clear_first:
        deleted = collection.delete_many({})
        print(f"🗑️  Cleared {deleted.deleted_count} existing documents")

    print("🧠 Loading Voyage AI embeddings...")
    embeddings = VoyageAIEmbeddings(
        model="voyage-3",
        voyage_api_key=os.getenv("VOYAGE_API_KEY"),
    )

    print(f"📚 Seeding {len(KNOWLEDGE_BASE)} rules into NexusRCM.knowledge_base...")
    MongoDBAtlasVectorSearch.from_documents(
        documents=KNOWLEDGE_BASE,
        embedding=embeddings,
        collection=collection,
        index_name="vector_index",
    )

    print("✅ Knowledge base seeded successfully!")
    print(f"   Total documents: {collection.count_documents({})}")
    print()
    print("⚠️  IMPORTANT: Ensure your Atlas Search index 'vector_index' is configured with:")
    print("   - Field: 'embedding', Type: vector")
    print("   - Dimensions: 1024 (for voyage-3)")
    print("   - Similarity: cosine")
    client.close()


if __name__ == "__main__":
    seed()
