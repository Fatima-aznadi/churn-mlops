import sys

try:
    from airflow.dag_processing.dagbag import DagBag
except ImportError:
    from airflow.models import DagBag

b = DagBag(dag_folder="dags")
print("DAGs chargés :", sorted(b.dags))
if b.import_errors:
    for f, e in b.import_errors.items():
        print("ERREUR", f, e)
    sys.exit(1)
if len(b.dags) < 2:
    sys.exit(f"Il faut au moins 2 DAGs, trouvé {len(b.dags)}")
