"""Check SAME against the NeurIPS 2026 hosting tables, including both PROV fields.

https://neurips.cc/Conferences/2026/EvaluationsDatasetsHosting
"""

import json
from pathlib import Path
import unittest
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]


class CroissantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = json.loads((ROOT / "croissant.json").read_text(encoding="utf-8"))

    def check_url(self, url, schemes=("https",)):
        parts = urlsplit(url)
        self.assertIn(parts.scheme, schemes)
        self.assertTrue(parts.netloc)

    def test_dataset_and_resources(self):
        d = self.dataset
        self.assertEqual(d["@type"], "sc:Dataset")
        self.assertEqual(d["name"], "SAME")
        self.assertEqual(d["conformsTo"], "http://mlcommons.org/croissant/1.1")
        self.check_url(d["url"])
        self.check_url(d["license"])
        for prefix, uri in {
            "sc": "https://schema.org/",
            "cr": "http://mlcommons.org/croissant/",
            "rai": "http://mlcommons.org/croissant/RAI/",
            "prov": "http://www.w3.org/ns/prov#",
        }.items():
            self.assertEqual(d["@context"][prefix], uri)
        expected = {line.split("  ", 1)[1] for line in
                    (ROOT / "MANIFEST.sha256").read_text().splitlines()}
        files = d["distribution"]
        self.assertEqual(len(files), len(expected))
        self.assertEqual({f["@id"] for f in files}, expected)
        for f in files:
            # Each resource has its own download URL. There are no FileSets.
            self.assertEqual(f["@type"], "cr:FileObject")
            self.check_url(f["contentUrl"])
            self.assertRegex(f["encodingFormat"], r"^[^/\s]+/[^/\s]+$")
            self.assertTrue((ROOT / f["@id"]).is_file())

    def test_panel_fields(self):
        records, = self.dataset["recordSet"]
        self.assertEqual(records["@id"], "panels")
        self.assertEqual(records["@type"], "cr:RecordSet")
        rows = json.loads((ROOT / "data/metadata.json").read_text())["panels"]
        self.assertTrue(rows)
        fields = records["field"]
        names = {"key", "pack", "task", "n_traces", "n_cases", "resampling_unit", "n_score_values"}
        self.assertEqual(len(fields), len(names))
        self.assertEqual({f["name"] for f in fields}, names)
        for f in fields:
            name = f["name"]
            self.assertEqual(f["@type"], "cr:Field")
            self.assertEqual(f["@id"], "panels/" + name)
            source = f["source"]
            self.assertEqual(source["fileObject"]["@id"], "data/metadata.json")
            self.assertEqual(source["extract"]["jsonPath"], "$.panels[*]." + name)
            dtype = {"sc:Text": str, "sc:Integer": int}[f["dataType"]]
            for row in rows:
                self.assertIs(type(row[name]), dtype)

    def test_rai_and_provenance(self):
        d = self.dataset
        for key in ("dataLimitations", "dataBiases", "personalSensitiveInformation",
                    "dataUseCases", "dataSocialImpact"):
            value = d["rai:" + key]
            self.assertIsInstance(value, str)
            self.assertTrue(value.strip())
        self.assertIs(d["rai:hasSyntheticData"], False)
        sources = d["prov:wasDerivedFrom"]
        self.assertEqual(len({s["@id"] for s in sources}), 8)
        for s in sources:
            self.check_url(s["@id"], ("http", "https"))
        steps = d["prov:wasGeneratedBy"]
        self.assertTrue(steps)
        agents = {a["@id"] for step in steps for a in step["prov:wasAssociatedWith"]
                  if a.get("@type") in ("prov:Agent", "prov:SoftwareAgent") and a.get("name")}
        self.assertTrue(agents)
        for step in steps:
            self.assertEqual(step["@type"], "prov:Activity")
            self.assertTrue(step["name"].strip())
            self.assertTrue(step["description"].strip())
            self.assertTrue(step["prov:wasAssociatedWith"])
            for agent in step["prov:wasAssociatedWith"]:
                self.assertIn(agent["@id"], agents)
        self.assertEqual(steps[0]["prov:used"], sources)
