"""Regression checks for the saved experiment. Run python -m unittest -v verify."""
import unittest
import pandas as pd
from src.cv import development
from src.utils import load_config, load_model
from src.model import predict_flows
from src.train import choose_threshold


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()
        cls.df = development(cls.cfg)
        cls.model = load_model(cls.cfg["output"]["model_path"])
        cls.fold = pd.read_csv("results/fold_assignments.csv")

    def test_no_targets(self):
        self.assertEqual(len(self.model["features"]), 42)
        self.assertFalse({"id","label","attack_cat"}.intersection(self.model["features"]))

    def test_no_profile_leakage(self):
        shared = [n for n in self.model["features"] if n not in {"sttl","dttl","ct_state_ttl"}]
        self.assertEqual(len(self.df), 107740)
        self.assertTrue(self.df.id.equals(self.fold.id))
        self.assertEqual(self.df.assign(fold=self.fold.fold).groupby(shared).fold.nunique().max(), 1)
        self.assertTrue((pd.crosstab(self.df.attack_cat, self.fold.fold)>0).all().all())

    def test_all_folds_count(self):
        for task, metric in [("binary","detection rate"),("multiclass","macro_f1"),("missing","detection rate")]:
            scores = pd.read_csv(f"results/folds_{task}.csv")
            summary = pd.read_csv(f"results/cv_{task}.csv").set_index("candidate")
            self.assertEqual(set(summary.index),set(self.cfg["cv"][task]))
            self.assertTrue(summary[metric+"_mean"].is_monotonic_decreasing)
            if task != "missing":
                self.assertEqual(self.model[task+"_name"],summary.index[0])
            for name, group in scores.groupby("candidate"):
                self.assertEqual(sorted(group.fold),[1,2,3,4,5])
                self.assertAlmostEqual(group[metric].mean(),summary.loc[name,metric+"_mean"])
                self.assertAlmostEqual(group[metric].std(),summary.loc[name,metric+"_sd"])
                if task != "multiclass":
                    self.assertLessEqual(summary.loc[name,"pooled_far"],0.05)

    def test_threshold(self):
        self.assertEqual(choose_threshold([0,0,1],[.11,.12,.9]),.13)
        self.assertIsNone(choose_threshold([0,1],[1.,1.]))
        self.assertAlmostEqual(self.model["threshold"],pd.read_csv("results/cv_binary.csv").threshold.iloc[0])

    def test_inference_unseen_and_consistent(self):
        flows = self.df.iloc[:50].copy()
        flows["state"] = "NEVER_SEEN"
        y = predict_flows(self.model,flows)
        self.assertTrue((y.alarm == y["predicted category"].ne("Normal")).all())
        self.assertTrue(y["P(attack)"].between(0,1).all())

    def test_outputs_reconcile(self):
        cm = pd.read_csv("results/confusion.csv",index_col=0).to_numpy()
        self.assertEqual(cm.sum(),82332)
        tn,fp,fn,tp = cm.ravel()
        d = pd.read_csv("results/test_binary.csv").iloc[-1]
        self.assertAlmostEqual(fp/(fp+tn),d["false alarm rate"])
        self.assertAlmostEqual(tp/(tp+fn),d["detection rate"])
        self.assertEqual(pd.read_csv("results/system_confusion.csv",index_col=0).to_numpy().sum(),82332)

