from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import Mock, patch

from test_checkpoint_store import OWNER, REF, COMMIT, BUNDLE, fixture, FakeStore
import archive_checkpoint_queue as queue
import checkpoint_store as archive


class MonitorTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)/"source"
        self.digest,self.candidate=fixture(self.root)
        self.store=FakeStore()
        self.registry={"schema":archive.REGISTRY_SCHEMA,"checkpoints":[]}
        self.part={"kernel_ref":REF,"source_commit":COMMIT,"profile":"starter","stage_length":512,
                   "dataset_ref":OWNER+"/approved-corpus","manifest_bundle_sha256":BUNDLE,
                   "parent_manifest_sha256":None,"max_steps":1,"approved_for_private_r2":True}

    def queue(self,*items):
        return {"schema":queue.SCHEMA,"approved":list(items)}

    def fetch(self,ref,path,pattern):
        self.assertEqual(ref,REF)
        for name in archive.META:
            shutil.copyfile(self.root/name,path/name)
        if "candidate-" in pattern:
            shutil.copytree(self.candidate,path/self.candidate.name)
        return True

    def test_empty_multiple_and_unapproved_queue(self):
        self.assertIsNone(queue.pending(self.queue(),self.registry,OWNER))
        self.assertEqual(queue.pending(self.queue(self.part),self.registry,OWNER),self.part)
        for bad in [self.queue(self.part,self.part),
                    self.queue(dict(self.part,approved_for_private_r2=False)),
                    self.queue(dict(self.part,max_steps=501)),
                    self.queue(dict(self.part,kernel_ref="otherowner/vishtuti-scratch-123")),
                    self.queue(dict(self.part,parent_manifest_sha256="f"*64))]:
            with self.assertRaises(ValueError):
                queue.pending(bad,self.registry,OWNER)

    def test_completed_part_archives_once_and_proposes_registry(self):
        result,receipt,proposal=queue.monitor(self.part,self.registry,OWNER,self.store,self.fetch)
        self.assertEqual(result["status"],"verified_private_r2")
        self.assertEqual(receipt["resume_manifest_sha256"],self.digest)
        self.assertEqual(proposal["checkpoints"],[receipt])
        self.assertIsNone(queue.pending(self.queue(self.part),proposal,OWNER))

    def test_repeated_poll_checks_existing_archive_without_upload(self):
        _,receipt,_=queue.monitor(self.part,self.registry,OWNER,self.store,self.fetch)
        self.store.put_once=Mock(side_effect=AssertionError("no repeated upload"))
        _,second,_=queue.monitor(self.part,self.registry,OWNER,self.store,self.fetch)
        self.assertEqual(receipt,second)
        self.store.put_once.assert_not_called()
        self.store.objects[archive.prefix(self.digest)+"model.safetensors"]=b"corrupt"
        with self.assertRaises(ValueError):
            queue.monitor(self.part,self.registry,OWNER,self.store,self.fetch)
        self.store.put_once.assert_not_called()

    def test_waiting_output_does_not_touch_r2(self):
        report,receipt,proposal=queue.monitor(self.part,self.registry,OWNER,self.store,
                                              lambda *args:True)
        self.assertEqual(report["status"],"awaiting_completed_kaggle_output")
        self.assertIsNone(receipt)
        self.assertIsNone(proposal)
        self.assertEqual(self.store.objects,{})

    def test_failed_metadata_query_is_not_pending(self):
        with self.assertRaises(RuntimeError):
            queue.monitor(self.part,self.registry,OWNER,self.store,lambda *args:False)
        self.assertEqual(self.store.objects,{})

    def test_registry_lineage_rejection_precedes_all_storage_writes(self):
        with patch.object(archive,"register",side_effect=ValueError("invalid parent lineage")):
            with self.assertRaises(ValueError):
                queue.monitor(self.part,self.registry,OWNER,self.store,self.fetch)
        self.assertEqual(self.store.objects,{})

    def test_failed_part_not_archived(self):
        p=self.root/archive.META[1]
        status=archive.read_json(p)
        status.update(state="failed")
        p.write_bytes(archive.canonical(status))
        fetch=Mock(side_effect=self.fetch)
        report,receipt,_=queue.monitor(self.part,self.registry,OWNER,self.store,fetch)
        self.assertEqual(report["status"],"failed_no_archive")
        self.assertIsNone(receipt)
        self.assertEqual(fetch.call_count,1)
        self.assertEqual(self.store.objects,{})

    def test_mismatched_approved_dataset_never_writes(self):
        with self.assertRaises(ValueError):
            queue.monitor(dict(self.part,manifest_bundle_sha256="e"*64),
                          self.registry,OWNER,self.store,self.fetch)
        self.assertEqual(self.store.objects,{})

    def test_completed_part_without_payload_never_writes(self):
        def metadata_only(ref,path,pattern):
            for name in archive.META:
                shutil.copyfile(self.root/name,path/name)
            return True
        with self.assertRaises(ValueError):
            queue.monitor(self.part,self.registry,OWNER,self.store,metadata_only)
        self.assertEqual(self.store.objects,{})


if __name__=="__main__":
    unittest.main()
