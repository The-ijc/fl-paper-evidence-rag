import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from urllib.error import HTTPError
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlparse

from pypdf import PdfReader


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "knowledge" / "raw"
FL100_DIR = RAW_DIR / "fl100"
CANDIDATES_PATH = PROJECT_ROOT / "data" / "knowledge" / "paper_candidates.jsonl"
MANIFEST_PATH = PROJECT_ROOT / "data" / "knowledge" / "papers_manifest.jsonl"
REPORT_PATH = PROJECT_ROOT / "data" / "knowledge" / "fl100_corpus_report.json"

OPENALEX_API = "https://api.openalex.org/works"
ARXIV_API = "https://arxiv.org/api/query"
SEMANTIC_SCHOLAR_API = "https://api.semanticscholar.org/graph/v1/paper/search"
USER_AGENT = "FL-LLM evidence-first corpus builder (academic research)"
TARGET_PAPER_COUNT = 100
TARGET_CANDIDATE_COUNT = 200

FAILED_DOWNLOAD_TITLES = {
    "Deep Gradient Compression: Reducing the Communication Bandwidth for Distributed Training",
    "How To Backdoor Federated Learning",
    "Federated Learning Meets Multi-objective Optimization",
    "Forgettable Federated Linear Learning with Certified Data Unlearning",
    "PersA-FL: Personalized Asynchronous Federated Learning",
    "SecureBoost: A Lossless Federated Learning Framework",
    "Towards Federated Learning at Scale: System Design",
    "Multi-Source Collaborative Gradient Discrepancy Minimization for Federated Domain Generalization",
    "Subgraph Federated Learning with Missing Neighbor Generation",
    "Resource-Efficient Federated Multimodal Learning via Layer-wise and Progressive Training",
    "FedRot-LoRA: Mitigating Rotational Misalignment in Federated LoRA",
    "Towards Quantum Federated Learning",
    "Enhanced Privacy and Communication Efficiency in Non-IID Federated Learning with Adaptive Quantization and Differential Privacy",
    "Exploiting Shared Representations for Personalized Federated Learning",
    "Decentralized and Model-Free Federated Learning: Consensus-Based Distillation in Function Space",
    "FedKD: Communication Efficient Federated Learning via Knowledge Distillation",
    "Federated Learning Based on Dynamic Regularization",
    "TAPFed: Threshold Secure Aggregation for Privacy-Preserving Federated Learning",
    "Learning to Backdoor Federated Learning",
}

CATEGORY_SPECS = {
    "foundations_general": [
        "federated learning",
        "federated averaging",
    ],
    "statistical_heterogeneity": [
        "non-IID federated learning",
        "client drift federated learning",
    ],
    "personalized_fl": [
        "personalized federated learning",
        "federated learning personalization",
    ],
    "model_heterogeneity": [
        "model heterogeneous federated learning",
        "heterogeneous models federated learning",
    ],
    "federated_distillation": [
        "federated distillation",
        "federated knowledge distillation",
    ],
    "communication_efficiency": [
        "communication efficient federated learning",
        "compressed federated learning",
    ],
    "federated_optimization": [
        "federated optimization",
        "adaptive federated optimization",
    ],
    "privacy_preserving": [
        "privacy preserving federated learning",
        "secure aggregation federated learning",
        "differential privacy federated learning",
    ],
    "security_robustness": [
        "Byzantine federated learning",
        "backdoor federated learning",
        "poisoning federated learning",
    ],
    "fairness": [
        "fair federated learning",
        "fairness federated learning",
    ],
    "federated_unlearning": [
        "federated unlearning",
        "machine unlearning federated learning",
    ],
    "asynchronous_fl": [
        "asynchronous federated learning",
        "staleness federated learning",
    ],
    "decentralized_fl": [
        "decentralized federated learning",
        "serverless federated learning",
    ],
    "vertical_fl": [
        "vertical federated learning",
        "vertical federated learning privacy",
    ],
    "cross_silo_device_systems": [
        "cross-device federated learning",
        "cross-silo federated learning",
        "system heterogeneity federated learning",
    ],
    "domain_adaptation_generalization": [
        "federated domain adaptation",
        "federated domain generalization",
    ],
    "federated_graph_learning": [
        "federated graph learning",
        "federated graph neural network",
    ],
    "federated_multimodal": [
        "multimodal federated learning",
        "federated multimodal learning",
    ],
    "federated_foundation_models": [
        "federated large language model",
        "federated foundation model",
        "federated LoRA",
    ],
    "systems_benchmarks_evaluation": [
        "federated learning benchmark",
        "federated learning framework",
        "federated learning evaluation",
    ],
}

# Canonical papers are resolved through the arXiv API by stable identifier, then
# receive selection priority over broad keyword-search results. IDs that do not
# resolve are ignored rather than replaced by an unverified title match.
CURATED_ARXIV_IDS = {
    "1812.06127": "statistical_heterogeneity",  # FedProx
    "1910.06378": "federated_optimization",  # SCAFFOLD
    "2007.07481": "federated_optimization",  # FedNova
    "2003.00295": "federated_optimization",  # FedOpt
    "2008.03606": "federated_optimization",  # MIME
    "2111.04263": "federated_optimization",  # FedDyn
    "2006.08848": "personalized_fl",  # pFedMe
    "2002.07948": "personalized_fl",  # Per-FedAvg
    "2102.07078": "personalized_fl",  # FedRep
    "2007.03797": "personalized_fl",  # FedAMP
    "2106.06042": "personalized_fl",  # FedBABU
    "2102.07623": "domain_adaptation_generalization",  # FedBN
    "2105.00243": "model_heterogeneity",  # FedProto
    "2010.01264": "model_heterogeneity",  # HeteroFL
    "2212.01548": "model_heterogeneity",  # FedRolex
    "1910.03581": "federated_distillation",  # FedMD
    "2006.07242": "federated_distillation",  # FedDF
    "2007.14513": "federated_distillation",  # FedGKT
    "2105.10056": "federated_distillation",  # FedGen
    "1712.01887": "communication_efficiency",  # DGC
    "1903.02891": "communication_efficiency",  # STC
    "1909.13014": "communication_efficiency",  # FedPAQ
    "2007.07682": "communication_efficiency",  # FetchSGD
    "1710.06963": "privacy_preserving",  # DP language models
    "1902.00146": "fairness",  # Agnostic FL
    "1905.10497": "fairness",  # q-FFL
    "2006.11489": "fairness",  # FedMGDA+
    "2110.00857": "fairness",  # FairFed
    "1703.02757": "security_robustness",  # Krum
    "1807.00459": "security_robustness",  # model replacement/backdoor
    "1911.07963": "security_robustness",  # distributed backdoors
    "1906.08935": "security_robustness",  # deep leakage
    "2003.14053": "security_robustness",  # gradient inversion
    "2007.05084": "security_robustness",  # attack of the tails
    "2012.13995": "security_robustness",  # FLTrust
    "2012.13891": "federated_unlearning",
    "1903.03934": "asynchronous_fl",  # FedAsync
    "2106.06639": "asynchronous_fl",  # FedBuff
    "1905.06731": "decentralized_fl",  # BrainTorrent
    "1908.07782": "decentralized_fl",  # segmented gossip
    "1905.09435": "decentralized_fl",  # MATCHA
    "1901.08755": "vertical_fl",  # SecureBoost
    "2007.06081": "vertical_fl",  # VAFL
    "1902.01046": "cross_silo_device_systems",  # FL at scale
    "2010.06081": "cross_silo_device_systems",  # Oort
    "2105.11367": "systems_benchmarks_evaluation",  # FedScale
    "1812.01097": "systems_benchmarks_evaluation",  # LEAF
    "2007.13518": "systems_benchmarks_evaluation",  # FedML
    "2007.14390": "systems_benchmarks_evaluation",  # Flower
    "2104.07145": "federated_graph_learning",  # FedGraphNN
    "2106.13430": "federated_graph_learning",  # FedSage+
    "1912.04977": "foundations_general",  # FL survey
    "2406.07925": "federated_foundation_models",  # FDLoRA
    "2409.05976": "federated_foundation_models",  # FLoRA
    "2409.15723": "federated_foundation_models",  # FedLLM survey
}

SEED_PAPERS = [
    {
        "file": "01_FedAvg_McMahan2017.pdf",
        "title": "Communication-Efficient Learning of Deep Networks from Decentralized Data",
        "category": "foundations_general",
        "secondary_categories": ["communication_efficiency", "federated_optimization"],
        "pdf_url": "https://proceedings.mlr.press/v54/mcmahan17a/mcmahan17a.pdf",
    },
    {
        "file": "02_FedProx_Li2020.pdf",
        "title": "Federated Optimization in Heterogeneous Networks",
        "category": "statistical_heterogeneity",
        "secondary_categories": ["federated_optimization"],
        "pdf_url": "https://proceedings.mlsys.org/paper/2020/file/1f5fe83998a09396ebe6477d9475ba0c-Paper.pdf",
    },
    {
        "file": "03_SCAFFOLD_Karimireddy2020.pdf",
        "title": "SCAFFOLD: Stochastic Controlled Averaging for Federated Learning",
        "category": "federated_optimization",
        "secondary_categories": ["statistical_heterogeneity"],
        "pdf_url": "https://proceedings.mlr.press/v119/karimireddy20a/karimireddy20a.pdf",
    },
    {
        "file": "04_FedNova_Wang2020.pdf",
        "title": "Tackling the Objective Inconsistency Problem in Heterogeneous Federated Optimization",
        "category": "federated_optimization",
        "secondary_categories": ["statistical_heterogeneity", "cross_silo_device_systems"],
        "pdf_url": "https://proceedings.neurips.cc/paper_files/paper/2020/file/564127c03caab942e503ee6f810f54fd-Paper.pdf",
    },
    {
        "file": "05_FedBN_Li2021.pdf",
        "title": "FedBN: Federated Learning on Non-IID Features via Local Batch Normalization",
        "category": "domain_adaptation_generalization",
        "secondary_categories": ["statistical_heterogeneity", "personalized_fl"],
        "pdf_url": "https://www.cse.cuhk.edu.hk/~qdou/papers/2021/%5BICLR%2721%5D%20FedBN%20Federated%20Learning%20on%20Non_iid%20Features%20via%20Local%20Batch%20Normalization.pdf",
    },
    {
        "file": "06_Ditto_Li2021.pdf",
        "title": "Ditto: Fair and Robust Federated Learning Through Personalization",
        "category": "personalized_fl",
        "secondary_categories": ["fairness", "security_robustness"],
        "pdf_url": "https://proceedings.mlr.press/v139/li21h/li21h.pdf",
    },
    {
        "file": "07_FedProto_Tan2022.pdf",
        "title": "FedProto: Federated Prototype Learning across Heterogeneous Clients",
        "category": "model_heterogeneity",
        "secondary_categories": ["personalized_fl", "federated_distillation"],
        "pdf_url": "https://ojs.aaai.org/index.php/AAAI/article/view/20819/20578",
    },
    {
        "file": "08_FedDF_Lin2020.pdf",
        "title": "Ensemble Distillation for Robust Model Fusion in Federated Learning",
        "category": "federated_distillation",
        "secondary_categories": ["model_heterogeneity"],
        "pdf_url": "https://proceedings.neurips.cc/paper_files/paper/2020/file/18df51b97ccd68128e994804f3eccc87-Paper.pdf",
    },
    {
        "file": "09_FedAsync_Xie2020.pdf",
        "title": "Asynchronous Federated Optimization",
        "category": "asynchronous_fl",
        "secondary_categories": ["federated_optimization", "cross_silo_device_systems"],
        "pdf_url": "https://arxiv.org/pdf/1903.03934",
    },
    {
        "file": "10_FL_Survey_Kairouz2021.pdf",
        "title": "Advances and Open Problems in Federated Learning",
        "category": "foundations_general",
        "secondary_categories": ["privacy_preserving", "systems_benchmarks_evaluation"],
        "pdf_url": "https://arxiv.org/pdf/1912.04977",
    },
    {
        "file": "11_FDLoRA_Qi2024.pdf",
        "title": "FDLoRA: Personalized Federated Learning of Large Language Model via Dual LoRA Tuning",
        "category": "federated_foundation_models",
        "secondary_categories": ["personalized_fl", "model_heterogeneity"],
        "pdf_url": "https://arxiv.org/pdf/2406.07925",
    },
    {
        "file": "12_FLoRA_Wang2024.pdf",
        "title": "FLoRA: Federated Fine-Tuning Large Language Models with Heterogeneous Low-Rank Adaptations",
        "category": "federated_foundation_models",
        "secondary_categories": ["model_heterogeneity", "communication_efficiency"],
        "pdf_url": "https://arxiv.org/pdf/2409.05976",
    },
    {
        "file": "13_FedLLM_Survey_Yao2024.pdf",
        "title": "Federated Large Language Models: Current Progress and Future Directions",
        "category": "federated_foundation_models",
        "secondary_categories": ["foundations_general"],
        "pdf_url": "https://arxiv.org/pdf/2409.15723",
    },
]

TRUSTED_PDF_DOMAINS = {
    "arxiv.org",
    "export.arxiv.org",
    "openreview.net",
    "proceedings.mlr.press",
    "proceedings.neurips.cc",
    "proceedings.mlsys.org",
    "raw.githubusercontent.com",
    "aclanthology.org",
    "www.usenix.org",
    "usenix.org",
    "ojs.aaai.org",
    "openaccess.thecvf.com",
    "eprint.iacr.org",
    "www.cse.cuhk.edu.hk",
}

TRUSTED_VENUE_TERMS = {
    "neurips", "icml", "iclr", "aistats", "aaai", "ijcai", "kdd",
    "the web conference", "www", "jmlr", "mlsys", "usenix", "ccs",
    "ndss", "cvpr", "iccv", "eccv", "acl", "emnlp", "naacl",
    "ieee", "acm", "pmlr", "machine learning research",
}


def normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def slugify(value: str, max_words: int = 6) -> str:
    words = re.findall(r"[a-z0-9]+", value.lower())[:max_words]
    return "-".join(words) or "paper"


def reconstruct_abstract(inverted_index: dict | None) -> str:
    if not inverted_index:
        return ""

    positioned_words = []

    for word, positions in inverted_index.items():
        positioned_words.extend((position, word) for position in positions)

    return " ".join(word for _, word in sorted(positioned_words))


def domain_for_url(url: str | None) -> str:
    if not url:
        return ""
    return urlparse(url).netloc.lower().removeprefix("www.")


def is_trusted_pdf_url(url: str | None) -> bool:
    domain = domain_for_url(url)
    return any(
        domain == trusted or domain.endswith(f".{trusted}")
        for trusted in TRUSTED_PDF_DOMAINS
    )


def source_name_from_url(url: str | None) -> str:
    domain = domain_for_url(url)
    mappings = [
        ("arxiv.org", "arxiv"),
        ("openreview.net", "openreview"),
        ("mlr.press", "pmlr"),
        ("neurips.cc", "neurips"),
        ("mlsys.org", "mlsys"),
        ("aclanthology.org", "acl_anthology"),
        ("usenix.org", "usenix"),
        ("aaai.org", "aaai"),
        ("thecvf.com", "cvf"),
        ("iacr.org", "iacr"),
        ("githubusercontent.com", "pmlr_github"),
    ]

    for suffix, source_name in mappings:
        if domain.endswith(suffix):
            return source_name

    return domain or "unknown"


def extract_arxiv_id(urls: list[str]) -> str | None:
    for url in urls:
        match = re.search(
            r"arxiv\.org/(?:abs|pdf)/([0-9]{4}\.[0-9]{4,5})(?:v\d+)?",
            url,
            flags=re.IGNORECASE,
        )
        if match:
            return match.group(1)
    return None


def choose_location(work: dict) -> tuple[str | None, str | None]:
    locations = []

    for location in [
        work.get("best_oa_location"),
        work.get("primary_location"),
        *(work.get("locations") or []),
    ]:
        if not location:
            continue
        pdf_url = location.get("pdf_url")
        if is_trusted_pdf_url(pdf_url):
            locations.append(location)

    if not locations:
        return None, None

    source_priority = {
        "pmlr": 0,
        "neurips": 1,
        "mlsys": 2,
        "openreview": 3,
        "acl_anthology": 4,
        "usenix": 5,
        "aaai": 6,
        "cvf": 7,
        "arxiv": 8,
        "pmlr_github": 9,
    }
    locations.sort(
        key=lambda item: source_priority.get(
            source_name_from_url(item.get("pdf_url")),
            20,
        )
    )
    chosen = locations[0]
    return chosen.get("pdf_url"), chosen.get("landing_page_url")


def publication_era(year: int) -> str:
    if year <= 2020:
        return "classic_2017_2020"
    if year <= 2023:
        return "mature_2021_2023"
    return "recent_2024_2026"


def quality_score(record: dict) -> float:
    citations = max(0, int(record.get("cited_by_count") or 0))
    venue = (record.get("venue") or "").lower()
    title = record["title"].lower()
    year = int(record["year"])

    score = math.log1p(citations) * 12
    if any(term in venue for term in TRUSTED_VENUE_TERMS):
        score += 22
    if year <= 2020:
        score += 10
    elif year <= 2023:
        score += 6
    if any(term in title for term in ["survey", "review", "overview"]):
        score -= 18
    if record.get("pdf_url"):
        score += 12
    return round(score, 4)


def arxiv_request(
    search_query: str = "",
    max_results: int = 50,
    sort_by: str = "relevance",
    sort_order: str = "descending",
    id_list: list[str] | None = None,
) -> ET.Element:
    params = {"start": 0, "max_results": max_results}
    if id_list:
        params["id_list"] = ",".join(id_list)
    else:
        params.update(
            {
                "search_query": search_query,
                "sortBy": sort_by,
                "sortOrder": sort_order,
            }
        )
    url = f"{ARXIV_API}?{urllib.parse.urlencode(params)}"

    if os.name == "nt":
        command = [
            "pwsh",
            "-NoProfile",
            "-Command",
            (
                f"(Invoke-WebRequest -Uri '{url}' -UseBasicParsing "
                "-AllowInsecureRedirect).Content"
            ),
        ]

        for attempt in range(6):
            try:
                result = subprocess.run(
                    command,
                    capture_output=True,
                    check=True,
                    timeout=90,
                )
                return ET.fromstring(result.stdout.decode("utf-8"))
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(min(60, 5 * (attempt + 1)))

    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})

    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return ET.parse(response).getroot()
        except Exception:
            if attempt == 5:
                raise
            time.sleep(min(60, 5 * (attempt + 1)))

    raise RuntimeError("arXiv request failed")


def search_arxiv_category(category: str, queries: list[str]) -> list[dict]:
    search_query = " OR ".join(
        f'all:"{query}"'
        for query in queries
    )
    atom = "http://www.w3.org/2005/Atom"
    arxiv = "http://arxiv.org/schemas/atom"
    result_sets = [
        (
            "relevance",
            arxiv_request(search_query, sort_by="relevance"),
        ),
        (
            "earliest",
            arxiv_request(
                search_query,
                sort_by="submittedDate",
                sort_order="ascending",
            ),
        ),
    ]
    records_by_title = {}

    for discovery_stream, root in result_sets:
        for rank, entry in enumerate(root.findall(f"{{{atom}}}entry"), start=1):
            title = " ".join(
                (entry.findtext(f"{{{atom}}}title") or "").split()
            )
            published = entry.findtext(f"{{{atom}}}published") or ""
            if not title or len(published) < 4:
                continue
            year = int(published[:4])
            if not 2017 <= year <= 2026:
                continue

            entry_id = entry.findtext(f"{{{atom}}}id") or ""
            arxiv_id = entry_id.rsplit("/", 1)[-1]
            arxiv_id = re.sub(r"v\d+$", "", arxiv_id)
            authors = [
                author.findtext(f"{{{atom}}}name")
                for author in entry.findall(f"{{{atom}}}author")
                if author.findtext(f"{{{atom}}}name")
            ]
            journal_ref = entry.findtext(f"{{{arxiv}}}journal_ref")
            doi = entry.findtext(f"{{{arxiv}}}doi")
            abstract = " ".join(
                (entry.findtext(f"{{{atom}}}summary") or "").split()
            )
            record = {
                "openalex_id": None,
                "title": title,
                "normalized_title": normalize_title(title),
                "authors": authors,
                "year": year,
                "publication_era": publication_era(year),
                "venue": journal_ref or "arXiv",
                "doi": doi,
                "arxiv_id": arxiv_id,
                "paper_url": f"https://arxiv.org/abs/{arxiv_id}",
                "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}",
                "source": "arxiv",
                "open_access": True,
                "cited_by_count": 0,
                "abstract": abstract,
                "categories_hit": [category],
                "discovery_streams": [discovery_stream],
            }
            rank_bonus = max(0, 52 - rank)
            if discovery_stream == "earliest":
                rank_bonus = max(0, 38 - rank / 2)
            record["quality_score"] = round(
                quality_score(record) + rank_bonus,
                4,
            )

            key = record["normalized_title"]
            if key in records_by_title:
                existing = records_by_title[key]
                existing["discovery_streams"] = sorted(
                    set(existing["discovery_streams"] + [discovery_stream])
                )
                existing["quality_score"] = max(
                    existing["quality_score"],
                    record["quality_score"],
                )
            else:
                records_by_title[key] = record

    return list(records_by_title.values())


def discover_curated_arxiv_candidates() -> list[dict]:
    root = arxiv_request(
        max_results=len(CURATED_ARXIV_IDS),
        id_list=list(CURATED_ARXIV_IDS),
    )
    atom = "http://www.w3.org/2005/Atom"
    arxiv = "http://arxiv.org/schemas/atom"
    records = []

    for entry in root.findall(f"{{{atom}}}entry"):
        entry_id = entry.findtext(f"{{{atom}}}id") or ""
        arxiv_id = re.sub(r"v\d+$", "", entry_id.rsplit("/", 1)[-1])
        category = CURATED_ARXIV_IDS.get(arxiv_id)
        title = " ".join(
            (entry.findtext(f"{{{atom}}}title") or "").split()
        )
        published = entry.findtext(f"{{{atom}}}published") or ""

        if category is None or not title or len(published) < 4:
            continue

        year = int(published[:4])
        if not 2017 <= year <= 2026:
            continue

        record = {
            "openalex_id": None,
            "title": title,
            "normalized_title": normalize_title(title),
            "authors": [
                author.findtext(f"{{{atom}}}name")
                for author in entry.findall(f"{{{atom}}}author")
                if author.findtext(f"{{{atom}}}name")
            ],
            "year": year,
            "publication_era": publication_era(year),
            "venue": entry.findtext(f"{{{arxiv}}}journal_ref") or "arXiv",
            "doi": entry.findtext(f"{{{arxiv}}}doi"),
            "arxiv_id": arxiv_id,
            "paper_url": f"https://arxiv.org/abs/{arxiv_id}",
            "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}",
            "source": "arxiv",
            "open_access": True,
            "cited_by_count": 0,
            "abstract": " ".join(
                (entry.findtext(f"{{{atom}}}summary") or "").split()
            ),
            "categories_hit": [category],
            "discovery_streams": ["curated_arxiv_id"],
            "curated": True,
            "preferred_category": category,
        }
        record["quality_score"] = round(quality_score(record) + 250, 4)
        records.append(record)

    print(
        f"Resolved {len(records)}/{len(CURATED_ARXIV_IDS)} "
        "curated arXiv identifiers."
    )
    return records


def semantic_scholar_request(query: str, limit: int = 50) -> dict:
    fields = ",".join(
        [
            "title",
            "year",
            "authors",
            "venue",
            "externalIds",
            "openAccessPdf",
            "citationCount",
            "url",
            "abstract",
        ]
    )
    params = {
        "query": query,
        "limit": limit,
        "fields": fields,
    }
    url = f"{SEMANTIC_SCHOLAR_API}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})

    for attempt in range(8):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.load(response)
        except HTTPError as error:
            if error.code != 429 or attempt == 7:
                raise
            retry_after = int(error.headers.get("Retry-After", "10"))
            time.sleep(max(retry_after, min(60, 5 * (attempt + 1))))
        except Exception:
            if attempt == 7:
                raise
            time.sleep(min(60, 5 * (attempt + 1)))

    raise RuntimeError("Semantic Scholar request failed")


def search_semantic_scholar_category(
    category: str,
    queries: list[str],
) -> list[dict]:
    data = semantic_scholar_request(queries[0])
    records = []

    for rank, work in enumerate(data.get("data", []), start=1):
        title = (work.get("title") or "").strip()
        year = work.get("year")
        if not title or not year or not 2017 <= int(year) <= 2026:
            continue

        external_ids = work.get("externalIds") or {}
        arxiv_id = external_ids.get("ArXiv")
        doi = external_ids.get("DOI")
        open_pdf = (work.get("openAccessPdf") or {}).get("url")

        if arxiv_id:
            paper_url = f"https://arxiv.org/abs/{arxiv_id}"
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"
        else:
            paper_url = work.get("url")
            pdf_url = open_pdf if is_trusted_pdf_url(open_pdf) else None

        record = {
            "openalex_id": None,
            "semantic_scholar_id": work.get("paperId"),
            "title": title,
            "normalized_title": normalize_title(title),
            "authors": [
                author.get("name")
                for author in work.get("authors") or []
                if author.get("name")
            ],
            "year": int(year),
            "venue": work.get("venue") or "Unknown",
            "doi": doi,
            "arxiv_id": arxiv_id,
            "paper_url": paper_url,
            "pdf_url": pdf_url,
            "source": source_name_from_url(pdf_url),
            "open_access": bool(pdf_url),
            "cited_by_count": int(work.get("citationCount") or 0),
            "abstract": work.get("abstract") or "",
            "categories_hit": [category],
        }
        record["quality_score"] = round(
            quality_score(record) + max(0, 30 - rank / 2),
            4,
        )
        records.append(record)

    return records


def openalex_request(params: dict) -> dict:
    url = f"{OPENALEX_API}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})

    for attempt in range(8):
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                return json.load(response)
        except HTTPError as error:
            if error.code != 429 or attempt == 7:
                raise
            retry_after = int(error.headers.get("Retry-After", "10"))
            wait_seconds = max(retry_after, min(60, 2 ** (attempt + 3)))
            print(f"OpenAlex rate limit; retrying in {wait_seconds}s...")
            time.sleep(wait_seconds)
        except Exception:
            if attempt == 7:
                raise
            time.sleep(min(60, 2 ** (attempt + 2)))

    raise RuntimeError("OpenAlex request failed")


def work_to_record(work: dict, category: str) -> dict | None:
    title = (work.get("display_name") or work.get("title") or "").strip()
    year = work.get("publication_year")

    if not title or not year or not 2017 <= int(year) <= 2026:
        return None

    pdf_url, paper_url = choose_location(work)
    primary_location = work.get("primary_location") or {}
    primary_source = primary_location.get("source") or {}
    all_urls = [
        url
        for location in work.get("locations") or []
        for url in [location.get("pdf_url"), location.get("landing_page_url")]
        if url
    ]
    if pdf_url:
        all_urls.append(pdf_url)

    doi = work.get("doi")
    if doi:
        doi = doi.removeprefix("https://doi.org/")

    record = {
        "openalex_id": (work.get("id") or "").removeprefix("https://openalex.org/"),
        "title": title,
        "normalized_title": normalize_title(title),
        "authors": [
            authorship.get("author", {}).get("display_name")
            for authorship in work.get("authorships") or []
            if authorship.get("author", {}).get("display_name")
        ],
        "year": int(year),
        "venue": primary_source.get("display_name") or "Unknown",
        "doi": doi,
        "arxiv_id": extract_arxiv_id(all_urls),
        "paper_url": paper_url or primary_location.get("landing_page_url"),
        "pdf_url": pdf_url,
        "source": source_name_from_url(pdf_url),
        "open_access": bool(work.get("open_access", {}).get("is_oa")),
        "cited_by_count": int(work.get("cited_by_count") or 0),
        "abstract": reconstruct_abstract(work.get("abstract_inverted_index")),
        "categories_hit": [category],
    }
    record["quality_score"] = quality_score(record)
    return record


def search_category(category: str, query: str) -> list[dict]:
    filters = ",".join(
        [
            f"title.search:{query}",
            "from_publication_date:2017-01-01",
            "to_publication_date:2026-12-31",
            "is_oa:true",
            "is_retracted:false",
        ]
    )
    data = openalex_request(
        {
            "filter": filters,
            "sort": "cited_by_count:desc",
            "per-page": 25,
        }
    )
    records = []

    for work in data.get("results", []):
        record = work_to_record(work, category)
        if record is not None:
            records.append(record)

    return records


def merge_candidate(target: dict, incoming: dict) -> None:
    target["categories_hit"] = sorted(
        set(target["categories_hit"] + incoming["categories_hit"])
    )
    if not target.get("pdf_url") and incoming.get("pdf_url"):
        target["pdf_url"] = incoming["pdf_url"]
        target["paper_url"] = incoming["paper_url"]
        target["source"] = incoming["source"]
    if len(incoming.get("abstract", "")) > len(target.get("abstract", "")):
        target["abstract"] = incoming["abstract"]
    target["quality_score"] = max(
        target["quality_score"],
        incoming["quality_score"],
    )
    target["discovery_streams"] = sorted(
        set(
            target.get("discovery_streams", [])
            + incoming.get("discovery_streams", [])
        )
    )
    if incoming.get("preferred_category"):
        target["preferred_category"] = incoming["preferred_category"]


def discover_candidates(provider: str) -> list[dict]:
    by_title: dict[str, dict] = {}

    for category, queries in CATEGORY_SPECS.items():
        print(f"Discovering {category}...")
        if provider == "arxiv":
            category_candidates = search_arxiv_category(category, queries)
        elif provider == "semantic_scholar":
            category_candidates = search_semantic_scholar_category(
                category,
                queries,
            )
        else:
            category_candidates = []
            for query in queries:
                category_candidates.extend(search_category(category, query))
                time.sleep(1.0)

        for candidate in category_candidates:
            key = candidate["normalized_title"]
            if key in by_title:
                merge_candidate(by_title[key], candidate)
            else:
                by_title[key] = candidate

        if provider == "arxiv":
            time.sleep(3.2)
        elif provider == "semantic_scholar":
            time.sleep(1.2)

    if provider == "arxiv":
        print("Resolving curated canonical papers...")
        for candidate in discover_curated_arxiv_candidates():
            key = candidate["normalized_title"]
            if key in by_title:
                merge_candidate(by_title[key], candidate)
                by_title[key]["curated"] = True
            else:
                by_title[key] = candidate

    all_candidates = list(by_title.values())
    category_queues = {}

    for category in CATEGORY_SPECS:
        category_items = [
            item
            for item in all_candidates
            if (
                item.get("preferred_category") == category
                or (
                    not item.get("preferred_category")
                    and category in item["categories_hit"]
                )
            )
        ]
        category_queues[category] = {
            era: sorted(
                [
                    item
                    for item in category_items
                    if publication_era(int(item["year"])) == era
                ],
                key=lambda item: item["quality_score"],
                reverse=True,
            )
            for era in [
                "classic_2017_2020",
                "mature_2021_2023",
                "recent_2024_2026",
            ]
        }

    selected = []
    selected_titles = set()

    era_cycle = [
        "mature_2021_2023",
        "classic_2017_2020",
        "mature_2021_2023",
        "recent_2024_2026",
        "mature_2021_2023",
        "classic_2017_2020",
        "mature_2021_2023",
        "recent_2024_2026",
        "mature_2021_2023",
        "recent_2024_2026",
    ]
    selection_round = 0

    while len(selected) < TARGET_CANDIDATE_COUNT:
        progress = False
        for category in CATEGORY_SPECS:
            preferred_era = era_cycle[selection_round % len(era_cycle)]
            era_order = [
                preferred_era,
                "mature_2021_2023",
                "classic_2017_2020",
                "recent_2024_2026",
            ]
            candidate = None

            for era in dict.fromkeys(era_order):
                queue = category_queues[category][era]
                while queue and queue[0]["normalized_title"] in selected_titles:
                    queue.pop(0)
                if queue:
                    candidate = queue.pop(0)
                    break

            if candidate is None:
                continue
            selected.append(candidate)
            selected_titles.add(candidate["normalized_title"])
            progress = True
            if len(selected) >= TARGET_CANDIDATE_COUNT:
                break
        if not progress:
            break
        selection_round += 1

    if len(selected) < 150:
        raise RuntimeError(
            f"Candidate pool too small: expected at least 150, got {len(selected)}"
        )

    CANDIDATES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CANDIDATES_PATH, "w", encoding="utf-8") as file:
        for item in selected:
            file.write(json.dumps(item, ensure_ascii=False) + "\n")

    return selected


def load_candidates() -> list[dict]:
    with open(CANDIDATES_PATH, "r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_manifest(records: list[dict]) -> None:
    temporary_path = MANIFEST_PATH.with_suffix(".jsonl.tmp")
    with open(temporary_path, "w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary_path.replace(MANIFEST_PATH)


def resume_manifest_acquisition() -> list[dict]:
    with open(MANIFEST_PATH, "r", encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]
    seen_hashes = {}

    for record in records:
        if record.get("download_status") != "downloaded":
            continue
        path = PROJECT_ROOT / record["local_path"]
        validation = validate_pdf(path)
        file_hash = sha256_file(path)
        if file_hash != record.get("sha256"):
            raise RuntimeError(f"SHA256 mismatch for checkpoint PDF: {path}")
        if file_hash in seen_hashes:
            raise RuntimeError(
                f"Duplicate checkpoint PDF: {record['paper_id']} and "
                f"{seen_hashes[file_hash]}"
            )
        seen_hashes[file_hash] = record["paper_id"]
        record.update(validation)
        record["acquisition_status"] = "downloaded"
        record["validation_status"] = "validated"

    pending_indices = [
        index
        for index, record in enumerate(records)
        if record.get("download_status") != "downloaded"
    ]
    print(
        f"Checkpoint contains {len(records) - len(pending_indices)} validated "
        f"PDFs; resuming {len(pending_indices)} records."
    )

    for position, record_index in enumerate(pending_indices, start=1):
        record = records[record_index]
        destination = PROJECT_ROOT / record["local_path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        record["download_attempts"] = int(record.get("download_attempts") or 0) + 1
        print(
            f"[{position}/{len(pending_indices)}] "
            f"{record['category']} | {record['title']}"
        )

        try:
            if destination.exists():
                validation = validate_pdf(destination)
            else:
                if not record.get("pdf_url"):
                    raise ValueError("No legal public PDF URL is recorded")
                download_pdf(record["pdf_url"], destination)
                validation = validate_pdf(destination)

            file_hash = sha256_file(destination)
            if file_hash in seen_hashes:
                duplicate_of = seen_hashes[file_hash]
                destination.unlink(missing_ok=True)
                raise ValueError(f"Duplicate PDF of {duplicate_of}")

            seen_hashes[file_hash] = record["paper_id"]
            record.update(validation)
            record["sha256"] = file_hash
            record["download_status"] = "downloaded"
            record["acquisition_status"] = "downloaded"
            record["validation_status"] = "validated"
            record["failure_reason"] = None
            record["notes"] = "Downloaded and validated during checkpoint resume"
            print(
                f"  VALIDATED: {validation['page_count']} pages, "
                f"{validation['file_size']} bytes"
            )
        except Exception as error:
            destination.unlink(missing_ok=True)
            record["download_status"] = "failed"
            record["acquisition_status"] = "failed"
            record["validation_status"] = "not_started"
            record["failure_reason"] = str(error)
            record["notes"] = (
                "Resume download or validation failed; legal source URL retained"
            )
            print(f"  FAILED: {error}")

        write_manifest(records)

    return records


def augment_candidates_with_curated(candidates: list[dict]) -> list[dict]:
    by_title = {item["normalized_title"]: item for item in candidates}

    for candidate in discover_curated_arxiv_candidates():
        key = candidate["normalized_title"]
        if key in by_title:
            merge_candidate(by_title[key], candidate)
            by_title[key]["curated"] = True
        else:
            by_title[key] = candidate

    curated = sorted(
        [item for item in by_title.values() if item.get("curated")],
        key=lambda item: (
            item.get("preferred_category", ""),
            -item["quality_score"],
        ),
    )
    fillers = sorted(
        [item for item in by_title.values() if not item.get("curated")],
        key=lambda item: item["quality_score"],
        reverse=True,
    )
    selected = (curated + fillers)[:TARGET_CANDIDATE_COUNT]

    with open(CANDIDATES_PATH, "w", encoding="utf-8") as file:
        for item in selected:
            file.write(json.dumps(item, ensure_ascii=False) + "\n")

    return selected


def resolve_seed_metadata(title: str, candidates: list[dict]) -> dict:
    normalized = normalize_title(title)
    exact = [item for item in candidates if item["normalized_title"] == normalized]
    if exact:
        return exact[0].copy()

    seed_fallbacks = {
        normalize_title(
            "Communication-Efficient Learning of Deep Networks from "
            "Decentralized Data"
        ): {
            "openalex_id": None,
            "title": title,
            "normalized_title": normalized,
            "authors": [
                "H. Brendan McMahan",
                "Eider Moore",
                "Daniel Ramage",
                "Seth Hampson",
                "Blaise Aguera y Arcas",
            ],
            "year": 2017,
            "venue": "AISTATS (PMLR 54)",
            "doi": None,
            "arxiv_id": "1602.05629",
            "paper_url": "https://proceedings.mlr.press/v54/mcmahan17a.html",
            "source": "pmlr",
            "open_access": True,
            "cited_by_count": 0,
            "abstract": "",
            "categories_hit": ["foundations_general"],
            "quality_score": 300,
        },
        normalize_title(
            "Ditto: Fair and Robust Federated Learning Through Personalization"
        ): {
            "openalex_id": None,
            "title": title,
            "normalized_title": normalized,
            "authors": [
                "Tian Li",
                "Shengyuan Hu",
                "Ahmad Beirami",
                "Virginia Smith",
            ],
            "year": 2021,
            "venue": "ICML (PMLR 139)",
            "doi": None,
            "arxiv_id": "2012.04221",
            "paper_url": "https://proceedings.mlr.press/v139/li21h.html",
            "source": "pmlr",
            "open_access": True,
            "cited_by_count": 0,
            "abstract": "",
            "categories_hit": ["personalized_fl"],
            "quality_score": 300,
        },
    }

    if normalized in seed_fallbacks:
        return seed_fallbacks[normalized]

    records = search_arxiv_category("foundations_general", [title])

    for item in records:
        if item["normalized_title"] == normalized:
            return item

    raise RuntimeError(f"Could not recover metadata for seed paper: {title}")


def make_paper_id(record: dict, used_ids: set[str]) -> str:
    first_author = record.get("authors", ["unknown"])[0] or "unknown"
    family_name = first_author.split()[-1]
    base = (
        f"{slugify(family_name, max_words=2)}-"
        f"{record['year']}-"
        f"{slugify(record['title'], max_words=5)}"
    )
    paper_id = base
    counter = 2
    while paper_id in used_ids:
        paper_id = f"{base}-{counter}"
        counter += 1
    used_ids.add(paper_id)
    return paper_id


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_pdf(path: Path) -> dict:
    if not path.exists():
        raise ValueError("file does not exist")
    if path.stat().st_size < 20_000:
        raise ValueError(f"file is too small: {path.stat().st_size} bytes")
    with open(path, "rb") as file:
        if file.read(5) != b"%PDF-":
            raise ValueError("file does not start with a PDF header")

    reader = PdfReader(str(path))
    page_count = len(reader.pages)
    if page_count < 2:
        raise ValueError(f"unexpected page count: {page_count}")

    extracted_characters = 0
    for page in reader.pages[: min(page_count, 5)]:
        extracted_characters += len((page.extract_text() or "").strip())
    if extracted_characters < 500:
        raise ValueError(
            "insufficient extractable text in the first five pages: "
            f"{extracted_characters} characters"
        )

    return {
        "file_size": path.stat().st_size,
        "page_count": page_count,
        "sample_extracted_characters": extracted_characters,
    }


def download_pdf(url: str, destination: Path) -> None:
    temporary_path = destination.with_suffix(".part")

    try:
        if os.name == "nt":
            command = [
                "curl.exe",
                "--fail",
                "--location",
                "--retry",
                "2",
                "--retry-all-errors",
                "--retry-delay",
                "4",
                "--connect-timeout",
                "30",
                "--max-time",
                "240",
                "--user-agent",
                USER_AGENT,
                "--output",
                str(temporary_path),
                url,
            ]
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=300,
            )
            if result.returncode != 0:
                raise RuntimeError(
                    result.stderr.strip()
                    or f"curl exited with code {result.returncode}"
                )
        else:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": USER_AGENT},
            )
            last_error = None
            for attempt in range(6):
                try:
                    with urllib.request.urlopen(request, timeout=120) as response:
                        with open(temporary_path, "wb") as file:
                            shutil.copyfileobj(response, file)
                    last_error = None
                    break
                except Exception as error:
                    last_error = error
                    temporary_path.unlink(missing_ok=True)
                    time.sleep(min(60, 4 * (attempt + 1)))
            if last_error is not None:
                raise last_error
        temporary_path.replace(destination)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def build_manifest_record(
    candidate: dict,
    paper_id: str,
    category: str,
    secondary_categories: list[str],
) -> dict:
    return {
        "paper_id": paper_id,
        "title": candidate["title"],
        "authors": candidate.get("authors", []),
        "year": candidate["year"],
        "venue": candidate.get("venue") or "Unknown",
        "category": category,
        "secondary_categories": sorted(set(secondary_categories)),
        "doi": candidate.get("doi"),
        "arxiv_id": candidate.get("arxiv_id"),
        "openalex_id": candidate.get("openalex_id"),
        "paper_url": candidate.get("paper_url"),
        "pdf_url": candidate.get("pdf_url"),
        "source": candidate.get("source") or "unknown",
        "open_access": bool(candidate.get("open_access", True)),
        "local_path": None,
        "sha256": None,
        "download_status": "pending",
        "acquisition_status": "pending",
        "validation_status": "pending",
        "file_size": None,
        "page_count": None,
        "sample_extracted_characters": None,
        "cited_by_count": candidate.get("cited_by_count", 0),
        "notes": "",
    }


def acquire_corpus(candidates: list[dict], target_count: int) -> list[dict]:
    FL100_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    used_ids = set()
    seen_titles = set()
    seen_dois = set()
    seen_arxiv_ids = set()
    seen_hashes: dict[str, str] = {}
    category_counts = Counter()
    era_counts = Counter()
    attempted_titles = set()

    def register_success(record: dict, path: Path, validation: dict) -> bool:
        file_hash = sha256_file(path)
        if file_hash in seen_hashes:
            record["download_status"] = "duplicate"
            record["sha256"] = file_hash
            record["notes"] = f"Duplicate PDF of {seen_hashes[file_hash]}"
            path.unlink(missing_ok=True)
            records.append(record)
            return False

        seen_hashes[file_hash] = record["paper_id"]
        record.update(validation)
        record["local_path"] = str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
        record["sha256"] = file_hash
        record["download_status"] = "downloaded"
        record["acquisition_status"] = "downloaded"
        record["validation_status"] = "validated"
        records.append(record)
        category_counts[record["category"]] += 1
        era_counts[publication_era(int(record["year"]))] += 1
        seen_titles.add(normalize_title(record["title"]))
        if record.get("doi"):
            seen_dois.add(record["doi"].lower())
        if record.get("arxiv_id"):
            seen_arxiv_ids.add(record["arxiv_id"].lower())
        return True

    for seed in SEED_PAPERS:
        metadata = resolve_seed_metadata(seed["title"], candidates)
        metadata["pdf_url"] = seed["pdf_url"]
        metadata["source"] = source_name_from_url(seed["pdf_url"])
        paper_id = make_paper_id(metadata, used_ids)
        destination = FL100_DIR / f"{paper_id}.pdf"
        shutil.copy2(RAW_DIR / seed["file"], destination)
        record = build_manifest_record(
            metadata,
            paper_id,
            seed["category"],
            seed["secondary_categories"],
        )
        record["notes"] = f"Retained from original 13-paper corpus: {seed['file']}"
        validation = validate_pdf(destination)
        register_success(record, destination, validation)
        attempted_titles.add(normalize_title(seed["title"]))

    candidates_by_category = {
        category: sorted(
            [
                item
                for item in candidates
                if (
                    item.get("preferred_category") == category
                    or (
                        not item.get("preferred_category")
                        and category in item["categories_hit"]
                    )
                )
            ],
            key=lambda item: item["quality_score"],
            reverse=True,
        )
        for category in CATEGORY_SPECS
    }

    def attempt(candidate: dict, primary_category: str) -> bool:
        normalized_title = candidate["normalized_title"]
        if normalized_title in attempted_titles or normalized_title in seen_titles:
            return False
        if candidate.get("doi") and candidate["doi"].lower() in seen_dois:
            return False
        if candidate.get("arxiv_id") and candidate["arxiv_id"].lower() in seen_arxiv_ids:
            return False

        attempted_titles.add(normalized_title)
        paper_id = make_paper_id(candidate, used_ids)
        secondary = [
            category
            for category in candidate["categories_hit"]
            if category != primary_category
        ]
        record = build_manifest_record(
            candidate,
            paper_id,
            primary_category,
            secondary,
        )

        if not candidate.get("pdf_url"):
            record["download_status"] = "failed"
            record["notes"] = "No PDF URL from a trusted open-access source"
            records.append(record)
            return False

        destination = FL100_DIR / f"{paper_id}.pdf"

        try:
            if destination.exists():
                print(f"Reusing [{primary_category}] {candidate['title']}")
                try:
                    validation = validate_pdf(destination)
                except Exception:
                    destination.unlink(missing_ok=True)
                    raise
            else:
                print(f"Downloading [{primary_category}] {candidate['title']}")
                download_pdf(candidate["pdf_url"], destination)
                validation = validate_pdf(destination)
        except Exception as error:
            destination.unlink(missing_ok=True)
            try:
                print(f"  Retrying download after: {error}")
                download_pdf(candidate["pdf_url"], destination)
                validation = validate_pdf(destination)
            except Exception as retry_error:
                destination.unlink(missing_ok=True)
                record["download_status"] = "failed"
                record["notes"] = str(retry_error)
                records.append(record)
                print(f"  FAILED: {retry_error}")
                return False

        return register_success(record, destination, validation)

    per_category_target = max(1, target_count // len(CATEGORY_SPECS))
    era_targets = {
        "classic_2017_2020": round(target_count * 0.25),
        "mature_2021_2023": round(target_count * 0.50),
        "recent_2024_2026": target_count
        - round(target_count * 0.25)
        - round(target_count * 0.50),
    }

    while any(
        category_counts[category] < per_category_target
        for category in CATEGORY_SPECS
    ):
        progress = False

        for category in CATEGORY_SPECS:
            if category_counts[category] >= per_category_target:
                continue

            available = [
                item
                for item in candidates_by_category[category]
                if item["normalized_title"] not in attempted_titles
            ]
            if not available:
                continue

            under_target = [
                item
                for item in available
                if era_counts[publication_era(int(item["year"]))]
                < era_targets[publication_era(int(item["year"]))]
            ]
            candidate = (under_target or available)[0]
            if attempt(candidate, category):
                progress = True

        if not progress:
            break

    ranked_candidates = sorted(
        candidates,
        key=lambda item: item["quality_score"],
        reverse=True,
    )

    for candidate in ranked_candidates:
        if sum(category_counts.values()) >= target_count:
            break
        available_categories = [
            category
            for category in candidate["categories_hit"]
            if category in CATEGORY_SPECS
        ]
        if not available_categories:
            continue
        primary_category = min(
            available_categories,
            key=lambda category: category_counts[category],
        )
        attempt(candidate, primary_category)

    downloaded_count = sum(
        1 for record in records if record["download_status"] == "downloaded"
    )
    if downloaded_count < target_count:
        raise RuntimeError(
            f"Could only acquire {downloaded_count} valid PDFs out of target {target_count}"
        )

    with open(MANIFEST_PATH, "w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    return records


def build_report(candidates: list[dict], records: list[dict]) -> dict:
    downloaded = [
        record for record in records if record["download_status"] == "downloaded"
    ]
    return {
        "candidate_count": len(candidates),
        "manifest_record_count": len(records),
        "downloaded_count": len(downloaded),
        "failed_count": sum(
            1 for record in records if record["download_status"] == "failed"
        ),
        "manual_download_required_count": sum(
            1
            for record in records
            if record["download_status"] == "manual_download_required"
        ),
        "duplicate_count": sum(
            1 for record in records if record["download_status"] == "duplicate"
        ),
        "retained_seed_count": sum(
            1 for record in downloaded if record["notes"].startswith("Retained")
        ),
        "category_distribution": dict(
            sorted(Counter(record["category"] for record in downloaded).items())
        ),
        "year_distribution": dict(
            sorted(Counter(str(record["year"]) for record in downloaded).items())
        ),
        "venue_distribution": dict(
            Counter(record["venue"] for record in downloaded).most_common()
        ),
        "source_distribution": dict(
            Counter(record["source"] for record in downloaded).most_common()
        ),
        "total_pages": sum(record["page_count"] for record in downloaded),
        "manifest_path": str(MANIFEST_PATH),
        "corpus_path": str(FL100_DIR),
    }


def finalize_offline_manifest(
    candidates: list[dict],
    target_count: int,
) -> list[dict]:
    """Build a balanced manifest after external download access is unavailable."""
    if target_count % len(CATEGORY_SPECS) != 0:
        raise ValueError("Offline finalization requires an even per-category target.")

    per_category_target = target_count // len(CATEGORY_SPECS)
    existing_paths = {path.stem: path for path in FL100_DIR.glob("*.pdf")}
    records = []
    selected_titles = set()
    selected_arxiv_ids = set()
    selected_dois = set()
    category_counts = Counter()
    used_ids = set()
    seen_hashes = {}

    def metadata_key_sets(record: dict) -> None:
        selected_titles.add(normalize_title(record["title"]))
        if record.get("arxiv_id"):
            selected_arxiv_ids.add(record["arxiv_id"].lower())
        if record.get("doi"):
            selected_dois.add(record["doi"].lower())

    def candidate_is_selected(candidate: dict) -> bool:
        return (
            candidate["normalized_title"] in selected_titles
            or bool(
                candidate.get("arxiv_id")
                and candidate["arxiv_id"].lower() in selected_arxiv_ids
            )
            or bool(
                candidate.get("doi")
                and candidate["doi"].lower() in selected_dois
            )
        )

    for seed in SEED_PAPERS:
        metadata = resolve_seed_metadata(seed["title"], candidates)
        metadata["pdf_url"] = seed["pdf_url"]
        metadata["source"] = source_name_from_url(seed["pdf_url"])
        paper_id = make_paper_id(metadata, used_ids)
        path = FL100_DIR / f"{paper_id}.pdf"
        if not path.exists():
            raise FileNotFoundError(f"Retained seed PDF is missing: {path}")
        validation = validate_pdf(path)
        record = build_manifest_record(
            metadata,
            paper_id,
            seed["category"],
            seed["secondary_categories"],
        )
        file_hash = sha256_file(path)
        record.update(validation)
        record["local_path"] = str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
        record["sha256"] = file_hash
        record["download_status"] = "downloaded"
        record["acquisition_status"] = "downloaded"
        record["validation_status"] = "validated"
        record["notes"] = f"Retained from original 13-paper corpus: {seed['file']}"
        records.append(record)
        category_counts[record["category"]] += 1
        seen_hashes[file_hash] = paper_id
        metadata_key_sets(record)

    candidate_by_stem = {}
    for candidate in candidates:
        temporary_ids = set()
        stem = make_paper_id(candidate, temporary_ids)
        candidate_by_stem[stem] = candidate

    unmatched_paths = []
    for stem, path in sorted(existing_paths.items()):
        if stem in {record["paper_id"] for record in records}:
            continue
        candidate = candidate_by_stem.get(stem)
        if candidate is None:
            unmatched_paths.append(path.name)
            continue
        if candidate_is_selected(candidate):
            continue

        eligible_categories = [
            candidate.get("preferred_category")
        ] if candidate.get("preferred_category") else [
            category
            for category in candidate["categories_hit"]
            if category in CATEGORY_SPECS
        ]
        primary_category = min(
            eligible_categories,
            key=lambda category: category_counts[category],
        )
        secondary_categories = [
            category
            for category in candidate["categories_hit"]
            if category != primary_category
        ]
        paper_id = make_paper_id(candidate, used_ids)
        if paper_id != stem:
            raise RuntimeError(
                f"Existing PDF ID is not reproducible: {stem} -> {paper_id}"
            )
        validation = validate_pdf(path)
        file_hash = sha256_file(path)
        if file_hash in seen_hashes:
            raise RuntimeError(
                f"Duplicate existing PDF: {path.name} and {seen_hashes[file_hash]}"
            )
        record = build_manifest_record(
            candidate,
            paper_id,
            primary_category,
            secondary_categories,
        )
        record.update(validation)
        record["local_path"] = str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
        record["sha256"] = file_hash
        record["download_status"] = "downloaded"
        record["acquisition_status"] = "downloaded"
        record["validation_status"] = "validated"
        record["notes"] = "Downloaded and validated before network access was lost"
        records.append(record)
        category_counts[primary_category] += 1
        seen_hashes[file_hash] = paper_id
        metadata_key_sets(record)

    if unmatched_paths:
        raise RuntimeError(
            "Could not map existing PDFs to candidate metadata: "
            + ", ".join(unmatched_paths)
        )

    ranked = sorted(
        candidates,
        key=lambda item: (
            bool(item.get("curated")),
            item["quality_score"],
        ),
        reverse=True,
    )
    for category in CATEGORY_SPECS:
        eligible = [
            candidate
            for candidate in ranked
            if (
                candidate.get("preferred_category") == category
                or (
                    not candidate.get("preferred_category")
                    and category in candidate["categories_hit"]
                )
            )
        ]
        for candidate in eligible:
            if category_counts[category] >= per_category_target:
                break
            if candidate_is_selected(candidate):
                continue
            paper_id = make_paper_id(candidate, used_ids)
            secondary_categories = [
                item
                for item in candidate["categories_hit"]
                if item != category
            ]
            record = build_manifest_record(
                candidate,
                paper_id,
                category,
                secondary_categories,
            )
            record["local_path"] = str(
                (FL100_DIR / f"{paper_id}.pdf").relative_to(PROJECT_ROOT)
            ).replace("\\", "/")
            if candidate["title"] in FAILED_DOWNLOAD_TITLES:
                record["download_status"] = "failed"
                record["acquisition_status"] = "failed"
                record["validation_status"] = "not_started"
                record["notes"] = (
                    "Download attempted but failed after external TCP/HTTP "
                    "access became unavailable; public PDF URL retained"
                )
            else:
                record["download_status"] = "not_started"
                record["acquisition_status"] = "not_started"
                record["validation_status"] = "not_started"
                record["notes"] = (
                    "Selected for the balanced corpus but download was not "
                    "started before the safe shutdown checkpoint"
                )
            records.append(record)
            category_counts[category] += 1
            metadata_key_sets(record)

    if len(records) != target_count or any(
        category_counts[category] != per_category_target
        for category in CATEGORY_SPECS
    ):
        raise RuntimeError(
            f"Could not finalize balanced offline manifest: {len(records)} records, "
            f"category counts={dict(category_counts)}"
        )

    with open(MANIFEST_PATH, "w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Discover and acquire a balanced 100-paper FL corpus."
    )
    parser.add_argument("--discover-only", action="store_true")
    parser.add_argument("--reuse-candidates", action="store_true")
    parser.add_argument("--augment-curated-only", action="store_true")
    parser.add_argument("--finalize-offline", action="store_true")
    parser.add_argument("--resume-manifest", action="store_true")
    parser.add_argument(
        "--provider",
        choices=["arxiv", "openalex", "semantic_scholar"],
        default="semantic_scholar",
    )
    parser.add_argument("--target", type=int, default=TARGET_PAPER_COUNT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.resume_manifest:
        candidates = load_candidates()
        records = resume_manifest_acquisition()
        report = build_report(candidates, records)
        REPORT_PATH.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    if args.finalize_offline:
        candidates = load_candidates()
        records = finalize_offline_manifest(candidates, args.target)
        report = build_report(candidates, records)
        REPORT_PATH.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    if args.augment_curated_only:
        candidates = augment_candidates_with_curated(load_candidates())
    elif args.reuse_candidates:
        candidates = load_candidates()
    else:
        candidates = discover_candidates(args.provider)

    print(f"Candidate pool: {len(candidates)}")
    print(f"Candidate manifest: {CANDIDATES_PATH}")

    if args.discover_only:
        return

    records = acquire_corpus(candidates, args.target)
    report = build_report(candidates, records)
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
