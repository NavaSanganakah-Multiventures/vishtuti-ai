import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch
from datetime import timedelta
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import approved_pilot_once as p

ENV={"GITHUB_REF":"refs/heads/main","GITHUB_EVENT_NAME":"schedule",
     "GITHUB_RUN_ATTEMPT":"1","KAGGLE_OWNER":p.OWNER}
REQUEST={"kernel_ref":"nasven/vishtuti-scratch-123","source_commit":"a"*40}


class ApprovedPilotOnce(unittest.TestCase):
    def test_scope_and_expiry(self):
        self.assertTrue(p.eligible(p.START,ENV))
        self.assertFalse(p.eligible(p.END,ENV))
        self.assertFalse(p.eligible(p.START-timedelta(seconds=1),ENV))
        for key,value in (("GITHUB_REF","refs/heads/other"),
                          ("GITHUB_EVENT_NAME","push"),("GITHUB_RUN_ATTEMPT","2"),
                          ("KAGGLE_OWNER","another")):
            self.assertFalse(p.eligible(p.START,{**ENV,key:value}))

    def test_same_queue_manual_trigger_requires_confirmation(self):
        manual = {**ENV, "GITHUB_EVENT_NAME":"workflow_dispatch"}
        self.assertFalse(p.eligible(p.START,manual))
        self.assertFalse(p.eligible(p.START,{**manual,"CONFIRM_PILOT":"false"}))
        self.assertTrue(p.eligible(p.START,{**manual,"CONFIRM_PILOT":"true"}))
        self.assertFalse(p.eligible(p.END,{**manual,"CONFIRM_PILOT":"true"}))
        self.assertFalse(p.eligible(p.START,{**manual,"CONFIRM_PILOT":"true","GITHUB_RUN_ATTEMPT":"2"}))

    def test_manual_dispatch_or_unknown_result_refuses(self):
        for result in [SimpleNamespace(returncode=1,stdout=""),
                       SimpleNamespace(returncode=0,stdout='{"total_count":1}'),
                       SimpleNamespace(returncode=0,stdout='{}')]:
            with patch.object(p.subprocess,"run",return_value=result):
                with self.assertRaises(ValueError):
                    p.check_no_manual_run()

    def test_only_exact_completed_read_only_runs_allowed(self):
        import json
        status={"id":51260492808,"status":"completed","conclusion":"success","run_attempt":1}
        collect={"id":51260801149,"status":"completed","conclusion":"success","run_attempt":1}
        def check(runs,total):
            result=SimpleNamespace(returncode=0,stdout=json.dumps({"workflow_runs":runs,"total_count":total}))
            with patch.object(p.subprocess,"run",return_value=result):
                p.check_no_manual_run()
        check([collect,status],2)
        check([status,collect],2)
        for runs,total in [([],0),([collect],1),([status],1),([collect,collect],2),
                           ([collect,status],3),([collect,status,{**collect,"id":999}],3),
                           ([{**status,"status":"in_progress"},collect],2),
                           ([status,{**collect,"run_attempt":2}],2),
                           ([status,{**collect,"conclusion":"failure"}],2)]:
            with self.assertRaises(ValueError):
                check(runs,total)

    def test_history_failure_diagnostic_does_not_echo_api_payload(self):
        import json
        result=SimpleNamespace(returncode=0,stdout=json.dumps({
            "total_count":1, "workflow_runs":[{"id":999,"status":"untrusted-value",
                "conclusion":"success","run_attempt":1,"private_field":"do-not-log"}]}))
        with patch.object(p.subprocess,"run",return_value=result), patch("builtins.print") as output:
            with self.assertRaises(ValueError):
                p.check_no_manual_run()
        diagnostic=" ".join(str(call) for call in output.call_args_list)
        self.assertIn("expected ID match=False",diagnostic)
        self.assertNotIn("untrusted-value",diagnostic)
        self.assertNotIn("do-not-log",diagnostic)

    def test_claim_conflict_does_not_read_back_or_retry(self):
        store=Mock()
        store.call.side_effect=RuntimeError("conflict")
        with self.assertRaises(RuntimeError):
            p.claim_once(store,REQUEST,"123")
        store.call.assert_called_once()
        self.assertIn("--if-none-match",store.call.call_args.args)
        store.get.assert_not_called()

    def test_claim_mismatch_refused(self):
        store=Mock()
        store.get.side_effect=lambda key,path,cap:path.write_bytes(b"other")
        with self.assertRaises(ValueError):
            p.claim_once(store,REQUEST,"123")

    def test_claim_verifies_fresh_bytes(self):
        store=Mock()
        sent=[]
        store.call.side_effect=lambda *args:sent.append(Path(args[-1]).read_bytes())
        store.get.side_effect=lambda key,path,cap:path.write_bytes(sent[0])
        p.claim_once(store,REQUEST,"123")
        self.assertEqual(store.call.call_count,1)
        self.assertEqual(store.get.call_count,1)

    def test_checked_dataset_pins_version_and_bundle(self):
        api=Mock()
        api.dataset_status.return_value='{"status":"ready","current_version_number":1}'
        client=api.build_kaggle_client.return_value.__enter__ = Mock(
            return_value=SimpleNamespace(datasets=SimpleNamespace(dataset_api_client=Mock(
                get_dataset=Mock(return_value=SimpleNamespace(is_private=True))))))
        api.build_kaggle_client.return_value.__exit__=Mock(return_value=False)
        downloaded=[]
        def download(ref,name,temp,**kwargs):
            downloaded.append((ref,name,kwargs))
            (Path(temp)/name).write_bytes(b"fixture")
        api.dataset_download_file.side_effect=download
        with patch.object(p.control,"bundle_hash",return_value=p.MANIFEST) as digest:
            p.checked_dataset(api,SimpleNamespace)
        api.dataset_status.assert_called_once_with(p.REF,format="json(status,current_version_number)")
        self.assertEqual([r[0] for r in downloaded],[p.REF+"/1"]*3)
        self.assertEqual([r[1] for r in downloaded],[p.control.FLAT_DATA_FILES[k] for k in p.control.MANIFEST_KEYS])
        digest.assert_called_once()
        with patch.object(p.control,"bundle_hash",return_value="wrong"):
            with self.assertRaisesRegex(ValueError,"manifest bundle mismatch"):
                p.checked_dataset(api,SimpleNamespace)

    def test_changed_version_refused_before_download(self):
        api=Mock()
        api.dataset_status.return_value='{"status":"ready","current_version_number":2}'
        with self.assertRaises(ValueError):
            p.checked_dataset(api,SimpleNamespace)
        api.dataset_download_file.assert_not_called()

    def test_manual_reserved_fixture_refuses(self):
        env={"GITHUB_REF":"refs/heads/main","OPERATION":"submit","DATASET_REF":p.REF}
        with patch.dict(os.environ,env,clear=True), patch.object(p.control,"preflight_and_package") as package:
            with self.assertRaisesRegex(ValueError,"reserved"):
                p.control.workflow()
            package.assert_not_called()

    def test_retry_requires_exact_old_claim_failure_and_quota(self):
        store=Mock()
        old={"purpose":"owner-approved five-step starter pilot","github_run_id":p.PREVIOUS_RUN,"kernel_ref":p.PREVIOUS_KERNEL,
             "source_commit":p.PREVIOUS_COMMIT,"manifest_bundle_sha256":p.MANIFEST}
        import json
        store.get.side_effect=lambda key,path,cap:path.write_text(json.dumps(old))
        api=Mock()
        api.kernels_status.return_value=SimpleNamespace(status=SimpleNamespace(name="ERROR"))
        api.kernels_logs.return_value="Scratch run refused or incomplete: CUDA explicitly requested but unavailable"
        api.quota_view.return_value=SimpleNamespace(gpu_quota=SimpleNamespace(
            total_time_allowed=timedelta(hours=30),time_used=timedelta(hours=1)))
        p.verify_previous_failure_and_quota(store,api)
        self.assertNotEqual(p.CLAIM,p.PREVIOUS_CLAIM)
        self.assertEqual(store.get.call_args.args[0],p.PREVIOUS_CLAIM)
        api.kernels_status.return_value=SimpleNamespace(status=SimpleNamespace(name="COMPLETE"))
        with self.assertRaises(ValueError):
            p.verify_previous_failure_and_quota(store,api)
        api.kernels_status.return_value=SimpleNamespace(status=SimpleNamespace(name="ERROR"))
        api.quota_view.return_value.gpu_quota.time_used=timedelta(hours=30)
        with self.assertRaises(ValueError):
            p.verify_previous_failure_and_quota(store,api)
        api.quota_view.return_value.gpu_quota.time_used=timedelta(hours=1)
        old["github_run_id"]="wrong"
        with self.assertRaisesRegex(ValueError,"previous pilot claim mismatch"):
            p.verify_previous_failure_and_quota(store,api)
        old["github_run_id"]=p.PREVIOUS_RUN
        old["purpose"]="wrong"
        with self.assertRaisesRegex(ValueError,"previous pilot claim mismatch"):
            p.verify_previous_failure_and_quota(store,api)
        old["purpose"]="owner-approved five-step starter pilot"
        old["extra"]=True
        with self.assertRaisesRegex(ValueError,"previous pilot claim mismatch"):
            p.verify_previous_failure_and_quota(store,api)

    def test_no_network_when_ineligible(self):
        with patch.object(p,"check_no_manual_run") as manual, patch.object(p,"checked_dataset") as dataset:
            p.run(ENV,p.END)
        manual.assert_not_called()
        dataset.assert_not_called()

    def test_failed_dataset_never_packages(self):
        env={**ENV,"KAGGLE_API_TOKEN":"fixture","GITHUB_RUN_ID":"123","GITHUB_SHA":"a"*40}
        with patch.object(p,"check_no_manual_run"), patch.object(p.archive,"R2"), patch.object(p,"verify_previous_failure_and_quota"), patch.object(p,"checked_dataset",side_effect=ValueError("not ready")), patch.object(p.control,"preflight_and_package") as package:
            with self.assertRaises(ValueError):
                p.run(env,p.START)
            package.assert_not_called()


if __name__=="__main__":
    unittest.main()
