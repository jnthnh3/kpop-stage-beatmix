"""Integration checks run with the standard library unittest runner and the public dependencies."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
import wave
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "scripts"))

import footage
from mixclock import inspect
from stagefx import crop_frame
from tempo import estimate
from verify_mix import tool,terminal_fade


class Decisions(unittest.TestCase):
    def test_known_pulse_and_silence(self):
        x=np.zeros(12000*12,dtype="f")
        for start in range(1800,len(x),6000):
            x[start:start+150]=np.sin(np.arange(150)*.34)*np.exp(-np.arange(150)/43)
        best=estimate(x)[0]
        self.assertAlmostEqual(best["bpm"],120,delta=.25)
        self.assertAlmostEqual(best["first_beat"],.15,delta=.018)
        with self.assertRaises(ValueError):
            estimate(x*0)

    def test_no_hidden_borrow_for_light(self):
        p={"mode":"light","frames":120,"fps":60,"share_fps":30,
           "clips":[{"at":0,"source":"A","fps":30,"first":0,"source_frames":30},
                    {"at":60,"source":"B","fps":60,"first":0,"source_frames":60,
                     "transition":{"pre":8,"post":12,"backing":"hold"}}]}
        self.assertEqual(inspect(p)["native_ranges"],[[0,30],[0,60]])
        p["mode"]="body"
        with self.assertRaises(ValueError):
            inspect(p)

    def test_safe_area(self):
        fake=object.__new__(footage.Take)
        fake.size=(90,160)
        fake.lo,fake.hi=0,3
        fake.clip={"safe":[.2,0,.85,1],"focus":[1.,0.]}
        fake.track=None
        fake.layout(320,180)
        x,y,w,h=fake.boxes[0]
        self.assertGreaterEqual(x,64)
        self.assertLessEqual(x+w,272.001)
        self.assertLessEqual(y+h,180.001)
        self.assertEqual(crop_frame(np.zeros((180,320,3),"uint8"),fake.boxes[0],fake.size).shape,(160,90,3))

    def test_terminal_fade_is_not_blanket_permission(self):
        p={"ending":{"fade_start":270},"fps":60}
        self.assertTrue(terminal_fade("black_start:4.9 black_end:4.983",p,5,60))
        self.assertFalse(terminal_fade("black_start:4.6 black_end:4.8",p,5,60))
        self.assertFalse(terminal_fade("black_start:3.4 black_end:4.983",p,5,60))
        self.assertFalse(terminal_fade("freeze_start:4.94",p,5,60))


class Workflow(unittest.TestCase):
    def call(self,*args,ok=0):
        env=os.environ.copy()
        env.pop("PYTHONPATH",None)
        env["PYTHONUTF8"]="1"
        proc=subprocess.run([sys.executable,str(ROOT/"beatmix.py"),*map(str,args)],env=env,
                            cwd=self.work,capture_output=True,encoding="utf-8",errors="replace")
        self.assertEqual(proc.returncode,ok,proc.stdout[-1200:]+proc.stderr[-1200:])
        return proc.stdout

    def test_downloaded_folder(self):
        with TemporaryDirectory(prefix="Stage Mix ") as d:
            self.work=Path(d)
            self.call("doctor")
            sources=["stage A.mp4","stage B.mp4"]
            for filename,fps in zip(sources,[30,60]):
                subprocess.run([tool("ffmpeg"),"-nostdin","-v","error","-f","lavfi","-i",
                                f"testsrc2=size=192x192:rate={fps}:duration=2.5","-c:v","libx264",
                                "-pix_fmt","yuv420p","-preset","veryfast",str(self.work/filename)],check=True)
            noise=np.random.default_rng(501).normal(0,900,(48000*4,2))
            for j in range(24000,len(noise),24000):
                noise[j:j+240]+=6200*np.sin(np.arange(240)*.18)[:,None]
            with wave.open(str(self.work/"song.wav"),"wb") as w:
                w.setparams((2,2,48000,0,"NONE","not compressed"))
                w.writeframes(noise.astype("<i2").tobytes())
            init=("init",*sources,"--music","song.wav","--beats",3,"--bpm",120,
                  "--size","108x192","--out","edit.json")
            self.call(*init)
            self.call(*init,ok=1)
            self.assertEqual(json.loads(self.call("check","edit.json"))["cuts"],[90])
            self.call("render","edit.json","--out","video")
            folder=self.work/"video"
            report=json.loads((folder/"report.json").read_text())
            self.assertTrue(report["trace_matches"])
            self.assertEqual(report["master"]["frames"],180)
            self.assertEqual(report["share"]["frames"],90)
            self.assertFalse(report["review"])
            with zipfile.ZipFile(folder/"phone.zip") as z:
                self.assertEqual(z.read("video.mp4"),(folder/"share.mp4").read_bytes())
            def digest():
                return hashlib.sha256((folder/"master.mp4").read_bytes()).hexdigest()
            before=digest()
            self.call("render","edit.json","--out","video",ok=1)
            self.assertEqual(before,digest())
            config=json.loads((self.work/"edit.json").read_text())
            config["mode"]="body"
            config["clips"][1]["first"]=10
            (self.work/"nomask.json").write_text(json.dumps(config))
            self.assertIn("mask",self.call_error("check","nomask.json"))

    def test_demo_second_take(self):
        with TemporaryDirectory(prefix="Stage Mix Demo ") as d:
            self.work=Path(d)
            self.call("doctor")
            self.call("demo","--out","demo-output")
            first=self.work/"demo-output"
            example=self.work/"examples"/"edit.json"
            example.parent.mkdir()
            example.write_bytes((ROOT/"examples"/"edit.json").read_bytes())
            self.call("check",example)
            plan=first/"edit.json"
            edit=json.loads(plan.read_text(encoding="utf-8"))
            self.assertEqual(edit["clips"][1]["shape"],"sweep")
            edit["clips"][1]["shape"]="round"
            plan.write_text(json.dumps(edit,indent=2)+"\n",encoding="utf-8")
            self.call("check",plan)
            self.call("render",plan,"--out","second-take")
            second=self.work/"second-take"
            for folder in (first,second):
                report=json.loads((folder/"report.json").read_text(encoding="utf-8"))
                self.assertTrue(report["trace_matches"])
                self.assertEqual(report["master"]["frames"],360)
                self.assertEqual(report["share"]["frames"],180)
                self.assertFalse(report["review"])
                self.assertGreater((folder/"trace.csv").stat().st_size,0)
                with zipfile.ZipFile(folder/"phone.zip") as z:
                    self.assertEqual(z.read("video.mp4"),(folder/"share.mp4").read_bytes())
            # Compare decoded video only; timestamps or metadata cannot satisfy this check.
            def video_digest(folder):
                return subprocess.check_output([tool("ffmpeg"),"-v","error","-nostdin",
                    "-i",str(folder/"master.mp4"),"-map","0:v:0","-f","hash","-hash","sha256","-"])
            self.assertNotEqual(video_digest(first),video_digest(second))

    def call_error(self,*args):
        r=subprocess.run([sys.executable,str(ROOT/"beatmix.py"),*args],cwd=self.work,
                         capture_output=True,encoding="utf-8",errors="replace")
        self.assertEqual(r.returncode,1)
        return r.stderr


if __name__=="__main__":
    unittest.main()
