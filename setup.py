from setuptools import find_packages, setup


setup(
    name="dna-enhancer-transformer",
    version="0.1.0",
    description="A small Transformer classifier for Genomic Benchmarks human enhancer data",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0",
        "genomic-benchmarks>=1.0.0",
        "scikit-learn>=1.3",
        "fastapi>=0.110",
        "uvicorn>=0.27",
    ],
)
