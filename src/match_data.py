import random

ROLES = {
    "ML Engineer": {
        "titles": ["Machine Learning Intern", "ML Engineer", "AI Engineer Intern"],
        "core": ["TensorFlow", "PyTorch", "Keras", "scikit-learn", "OpenCV", "MLflow"],
        "degrees": ["B.Tech in Artificial Intelligence", "M.Tech in Machine Learning", "B.Tech in Computer Science"],
    },
    "Data Analyst": {
        "titles": ["Data Analyst Intern", "Data Analyst", "BI Analyst"],
        "core": ["Pandas", "Tableau", "Excel", "Matplotlib", "Seaborn", "Plotly", "PowerBI"],
        "degrees": ["B.Sc in Data Science", "M.Sc in Statistics", "BCA in Computer Applications"],
    },
    "Backend Engineer": {
        "titles": ["Software Engineering Intern", "Backend Developer", "API Engineer"],
        "core": ["FastAPI", "Flask", "PostgreSQL", "MongoDB", "Java", "Go", "REST API"],
        "degrees": ["B.Tech in Computer Science", "B.E. in Information Technology", "BCA in Computer Applications"],
    },
    "NLP Engineer": {
        "titles": ["NLP Engineer", "Research Assistant", "Applied Scientist Intern"],
        "core": ["Transformers", "Hugging Face", "spaCy", "NLTK", "PyTorch", "BERT"],
        "degrees": ["M.Tech in Machine Learning", "B.Tech in Artificial Intelligence", "B.Tech in Computer Science"],
    },
    "Cloud DevOps": {
        "titles": ["DevOps Intern", "Cloud Engineer", "Platform Engineer"],
        "core": ["Docker", "Kubernetes", "AWS", "GCP", "Azure", "Airflow", "Bash"],
        "degrees": ["B.E. in Information Technology", "B.Tech in Computer Science", "BCA in Computer Applications"],
    },
}

SHARED_SKILLS = ["Python", "SQL", "Git", "Linux", "Jupyter", "NumPy"]


def format_profile(title, degree, skills):
    """Canonical text format for both synthetic profiles and parsed resume outputs."""
    return f"title {title} degree {degree} skills {' '.join(skills)}".lower()


def make_jd(role):
    spec = ROLES[role]
    req = random.sample(spec["core"], k=random.randint(3, 5))
    shared = random.sample(SHARED_SKILLS, k=random.randint(1, 3))
    title = random.choice(spec["titles"])
    deg = random.choice(spec["degrees"])
    return f"seeking {title} with {deg} skills {' '.join(req + shared)}".lower()


def make_resume(role, noise=True):
    spec = ROLES[role]
    core = random.sample(spec["core"], k=random.randint(3, 5))
    shared = random.sample(SHARED_SKILLS, k=random.randint(1, 3))
    # Occasionally include 1 off-role skill so the model learns overall fit, not single keywords
    extra = []
    if noise and random.random() < 0.4:
        other = random.choice([r for r in ROLES if r != role])
        extra = [random.choice(ROLES[other]["core"])]
    title = random.choice(spec["titles"])
    deg = random.choice(spec["degrees"])
    skills = core + shared + extra
    random.shuffle(skills)
    return format_profile(title, deg, skills)


def make_triplets(n, seed=1):
    """Returns (anchors, positives, negatives) lists of strings."""
    random.seed(seed)
    roles = list(ROLES.keys())
    anchors, positives, negatives = [], [], []
    for _ in range(n):
        pos_role = random.choice(roles)
        neg_role = random.choice([r for r in roles if r != pos_role])
        anchors.append(make_jd(pos_role))
        positives.append(make_resume(pos_role))
        negatives.append(make_resume(neg_role))
    return anchors, positives, negatives