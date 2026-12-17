from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
DATA=ROOT/"data"
RESULTS=ROOT/"results"
FIGS=ROOT/"docs"/"figs"
SEED=0
K=10
URLS={
"sift":"https://ann-benchmarks.com/sift-128-euclidean.hdf5",
"glove":"https://ann-benchmarks.com/glove-100-angular.hdf5",
"qqp":"http://qim.fs.quoracdn.net/quora_duplicate_questions.tsv",
}
FILES={
"sift":"sift-128-euclidean.hdf5",
"glove":"glove-100-angular.hdf5",
"qqp":"quora_duplicate_questions.tsv",
}