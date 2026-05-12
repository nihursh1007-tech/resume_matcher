import math

SKILL_ALIASES = {
    "python": "python",
    "pyhton": "python",
    "java": "java",
    "javascript": "javascript",
    "javascrpit": "javascript",
    "js": "javascript",
    "typescript": "typescript",
    "typescrpit": "typescript",
    "c++": "cpp",
    "cpp": "cpp",
    "r": "r",
    "kotlin": "kotlin",

    "machinelearning": "machine_learning",
    "machine learning": "machine_learning",
    "ml": "machine_learning",
    "sklearn": "machine_learning",

    "deeplearning": "deep_learning",
    "deep learning": "deep_learning",
    "deep-learning": "deep_learning",

    "tensorflow": "tensorflow",
    "pytorch": "pytorch",
    "keras": "keras",

    "nlp": "nlp",
    "bert": "bert",
    "xgboost": "xgboost",

    "feature engineering": "feature_engineering",

    "statistics": "statistics",
    "stats": "statistics",

    "regression": "regression",
    "clustering": "clustering",

    "data-viz": "data_visualization",
    "data visualization": "data_visualization",
    "data viz": "data_visualization",
    "matplotlib": "data_visualization",
    "tableau": "data_visualization",
    "power-bi": "data_visualization",
    "power bi": "data_visualization",
    "powerbi": "data_visualization",

    "pandas": "pandas",
    "numpy": "numpy",

    "react": "react",
    "reacts": "react",
    "reactjs": "react",

    "vue": "vue",
    "vue.js": "vue",
    "vuejs": "vue",

    "redux": "redux",
    "tailwind": "tailwind",

    "html/css": "html_css",
    "html css": "html_css",
    "html": "html_css",
    "css": "html_css",

    "jest": "jest",
    "graphql": "graphql",

    "node.js": "nodejs",
    "nodejs": "nodejs",
    "node js": "nodejs",

    "flask": "flask",

    "spring boot": "spring_boot",
    "springboot": "spring_boot",

    "rest api": "rest_api",
    "rest": "rest_api",
    "restapi": "rest_api",

    "microservices": "microservices",

    "sql": "sql",
    "mysql": "mysql",
    "mysq": "mysql",

    "postgresql": "postgresql",
    "postgres": "postgresql",

    "mongodb": "mongodb",
    "redis": "redis",

    "docker": "docker",

    "kubernetes": "kubernetes",
    "kubernates": "kubernetes",
    "k8s": "kubernetes",

    "ci/cd": "ci_cd",
    "cicd": "ci_cd",
    "ci cd": "ci_cd",

    "aws": "aws",

    "android": "android",
    "firebase": "firebase",

    "algorithms": "algorithms",
    "algoritms": "algorithms",

    "data structure": "data_structures",
    "data structures": "data_structures",

    "competitive programming": "competitive_programming",

    "ui/ux": "ui_ux",
    "ui ux": "ui_ux",

    "figma": "figma",
}

MULTI_WORD_KEYS = sorted(
    [k for k in SKILL_ALIASES if " " in k],
    key=lambda x: -len(x)
)


def normalize_skills(raw):
    tokens = [t.strip().lower() for t in raw.split(",")]

    canonical = []

    for token in tokens:
        matched = False

        for phrase in MULTI_WORD_KEYS:
            if token == phrase:
                canonical.append(SKILL_ALIASES[phrase])
                matched = True
                break

        if not matched:
            if token in SKILL_ALIASES:
                canonical.append(SKILL_ALIASES[token])

    seen = set()
    deduped = []

    for skill in canonical:
        if skill not in seen:
            seen.add(skill)
            deduped.append(skill)

    return deduped


def build_vocabulary(all_skills):
    vocab_set = set()

    for skills in all_skills:
        vocab_set.update(skills)

    return sorted(vocab_set)


def compute_df(all_skills, vocab):
    df = {skill: 0 for skill in vocab}

    for skills in all_skills:
        for skill in set(skills):
            if skill in df:
                df[skill] += 1

    return df


def compute_tfidf_vector(skills, vocab, df, n_docs):
    n = len(skills)
    skill_set = set(skills)

    vector = []

    for skill in vocab:
        if skill in skill_set:
            tf = 1.0 / n
            idf = math.log(n_docs / df[skill])
            vector.append(tf * idf)
        else:
            vector.append(0.0)

    return vector


def build_jd_vector(jd_raw_skills, vocab):
    normalized = set()

    for raw in jd_raw_skills:
        token = raw.strip().lower()

        matched = False

        for phrase in MULTI_WORD_KEYS:
            if token == phrase:
                normalized.add(SKILL_ALIASES[phrase])
                matched = True
                break

        if not matched and token in SKILL_ALIASES:
            normalized.add(SKILL_ALIASES[token])

    return [1 if skill in normalized else 0 for skill in vocab]


def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))

    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot / (norm_a * norm_b)


RESUMES = [
    {"id": "01", "name": "Arjun Sharma", "raw": "Pyhton, MachineLearning, SQL, pandas, numpy, Deep-learning"},
    {"id": "02", "name": "Priya Nair", "raw": "JavaScrpit, Reacts, Node.JS, MongoDb, REST api, HTML/CSS"},
    {"id": "03", "name": "Rahul Gupta", "raw": "Java, Spring Boot, MySql, Microservices, Docker, kubernates"},
    {"id": "04", "name": "Sneha Patel", "raw": "Python, TensorFlow, Keras, NLP, BERT, data-viz, matplotlib"},
    {"id": "05", "name": "Vikram Singh", "raw": "C++, Algoritms, Data Structure, competitive programming, python"},
    {"id": "06", "name": "Ananya Krishnan", "raw": "javascript, vue.js, python, flask, PostgreSQL, AWS, CI/CD"},
    {"id": "07", "name": "Karan Mehta", "raw": "Python, Sklearn, XGboost, feature engineering, SQL, tableau"},
    {"id": "08", "name": "Deepika Rao", "raw": "Java, Android, Kotlin, Firebase, REST, UI/UX, figma"},
    {"id": "09", "name": "Aditya Kumar", "raw": "Reactjs, TypeScrpit, GraphQL, redux, tailwind, nodejs, jest"},
    {"id": "10", "name": "Meera Iyer", "raw": "python, R, statistics, ML, regression, clustering, Power-BI"},
]

JDS = [
    {
        "id": "JD-1",
        "company": "Kakao",
        "role": "ML Engineer",
        "skills": [
            "Python",
            "Machine Learning",
            "Deep Learning",
            "TensorFlow",
            "PyTorch",
            "SQL",
            "Data Visualization",
            "NLP",
            "BERT",
            "Feature Engineering",
            "Statistics"
        ]
    },
    {
        "id": "JD-2",
        "company": "Naver",
        "role": "Backend Engineer",
        "skills": [
            "Java",
            "Spring Boot",
            "MySQL",
            "PostgreSQL",
            "Microservices",
            "Docker",
            "Kubernetes",
            "REST API",
            "CI/CD",
            "Redis"
        ]
    },
    {
        "id": "JD-3",
        "company": "Line",
        "role": "Frontend Engineer",
        "skills": [
            "JavaScript",
            "React",
            "Vue",
            "TypeScript",
            "REST API",
            "HTML/CSS",
            "Node.js",
            "GraphQL",
            "Redux",
            "Jest",
            "AWS"
        ]
    },
]


def main():
    n_docs = len(RESUMES)

    for r in RESUMES:
        r["skills"] = normalize_skills(r["raw"])

    print("=" * 60)
    print("STEP 1-2: Normalized & Deduplicated Skills")
    print("=" * 60)

    for r in RESUMES:
        print(f"[{r['id']}] {r['name']}: {r['skills']}")

    all_skills = [r["skills"] for r in RESUMES]

    vocab = build_vocabulary(all_skills)

    print(f"\nSTEP 3: Vocabulary ({len(vocab)} terms)")
    print(vocab)

    df = compute_df(all_skills, vocab)

    print("\nSTEP 4a: Document Frequencies")

    for skill in vocab:
        print(
            f"  {skill}: "
            f"df={df[skill]}, "
            f"idf=ln({n_docs}/{df[skill]})="
            f"{math.log(n_docs / df[skill]):.6f}"
        )

    for r in RESUMES:
        r["tfidf"] = compute_tfidf_vector(
            r["skills"],
            vocab,
            df,
            n_docs
        )

    print("\nSTEP 4b: TF-IDF Vectors (non-zero only)")

    for r in RESUMES:
        non_zero = {
            vocab[i]: round(r["tfidf"][i], 6)
            for i in range(len(vocab))
            if r["tfidf"][i] > 0
        }

        print(f"[{r['id']}] {r['name']}: {non_zero}")

    for jd in JDS:
        jd["vector"] = build_jd_vector(jd["skills"], vocab)

    print("\nSTEP 5: JD Binary Vectors (active skills only)")

    for jd in JDS:
        active = [
            vocab[i]
            for i in range(len(vocab))
            if jd["vector"][i] == 1
        ]

        print(f"{jd['id']}: {active}")

    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)

    for jd in JDS:
        scores = []

        for r in RESUMES:
            sim = cosine_similarity(r["tfidf"], jd["vector"])
            scores.append((r["name"], sim))

        scores.sort(key=lambda x: (-round(x[1], 10), x[0]))

        top3 = scores[:3]

        print(f"\n{jd['id']} -- {jd['company']} ({jd['role']})")

        print(
            ", ".join(
                f"{name} ({score:.2f})"
                for name, score in top3
            )
        )


if __name__ == "__main__":
    main()