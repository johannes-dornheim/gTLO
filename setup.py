from pathlib import Path

from setuptools import find_packages, setup

README = Path(__file__).parent.joinpath("README.md").read_text(encoding="utf-8")

setup(
    name="gtlo",
    version="0.1.0",
    description="gTLO: A Generalized and Non-linear Multi-Objective Deep Reinforcement Learning Approach",
    long_description=README,
    long_description_content_type="text/markdown",
    author="Johannes Dornheim",
    author_email="johannes.dornheim@mailbox.org",
    license="MIT",
    python_requires=">=3.6,<3.7",
    keywords=[
        "reinforcement-learning",
        "multi-objective",
        "morl",
        "openai-gym",
        "deep-learning",
    ],
    url="https://github.com/johannes-dornheim/gTLO",
    project_urls={
        "Paper": "https://arxiv.org/abs/2204.04988",
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    install_requires=[
        "numpy>=1.18,<1.20",
        "gym==0.18.3",
        "Pillow>=7,<9",
        "stable-baselines==2.10.2",
    ],
    extras_require={
        "dev": [
            "pytest>=6.2,<7",
            "pytest-cov>=3,<4",
            "flake8==4.0.1; python_version < '3.8'",
            "flake8>=7,<8; python_version >= '3.8'",
            "flake8-bugbear>=24,<26; python_version >= '3.8'",
        ]
    },
    packages=find_packages(include=["gtlo", "gtlo.*"]),
    include_package_data=False,
)
