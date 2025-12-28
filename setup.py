from setuptools import setup, find_packages

setup(
    name="bcr_clones",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "pandas",
        "numpy",
        "scipy",
        "matplotlib",
        "seaborn",
        "plotly"
    ],
    extras_require={
        "hilary": ["hilary>=0.1.0"],
        "all": ["hilary>=0.1.0"]
    },
    author="Liel Cohen Lavi",
    description="A package for BCR clone assignment using V-J gene combinations, CDR3 length and hierarchical clustering using hamming distance",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/liel-cohen/bcr_clones",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.6",
) 