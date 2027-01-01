import tempfile, unittest, json
from pathlib import Path
from unittest.mock import patch, MagicMock
import numpy as np
from src.real_twin import simulate,topology,shortest,generate_routes,Weather,weather,phase_mask,Pollution,import_osm
XML='''<net><edge id="a"><lane id="a_0" length="100" shape="0,0 100,0"/></edge><edge id="b"><lane id="b_0" length="100" shape="100,0 100,100"/></edge><edge id="c"><lane id="c_0" length="100" shape="100,100 0,0"/></edge><connection from="a" to="b" fromLane="0" toLane="0"/><connection from="b" to="c" fromLane="0" toLane="0"/><connection from="c" to="a" fromLane="0" toLane="0"/><tlLogic id="j" programID="0" type="static"><phase duration="30" state="Gr"/><phase duration="3" state="yr"/><phase duration="30" state="rG"/><phase duration="3" state="ry"/></tlLogic></net>'''
class Phase7(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup); self.root=Path(self.tmp.name); self.net=self.root/"n.xml"; self.net.write_text(XML)
    def test_topology(self):
        t=topology(self.net); self.assertEqual(shortest(t,"a","c"),["a","b","c"]); self.assertEqual(t["bounds"],[0,0,100,100]); self.assertEqual(len(t["programs"]),1)
    def test_routes(self):
        a=self.root/"a.xml"; b=self.root/"b.xml"; generate_routes(self.net,a,8,20,3,1); generate_routes(self.net,b,8,20,3,1); self.assertEqual(a.read_bytes(),b.read_bytes()); self.assertIn(b'emergency_0',a.read_bytes())
    def test_masks(self):
        p=topology(self.net)["programs"]["j"]["0"]; self.assertEqual(phase_mask(p,0,0),[True,True,False]); self.assertEqual(phase_mask(p,0,12),[True,True,True]); self.assertEqual(phase_mask(p,1,12),[True,False,False]); self.assertFalse(phase_mask(p,0,45)[1]); p["phases"][1]["state"]="rG"; self.assertEqual(phase_mask(p,0,12),[True,False,False])
    def test_weather(self):
        self.assertAlmostEqual(Weather(3,90).uv[0],-3); self.assertRaises(ValueError,Weather,-1); self.assertIn("offline",weather("hitec-city").source)
        with patch("src.real_twin.urlopen",side_effect=OSError): self.assertIn("offline",weather("hitec-city",online=True).source)
    def test_cache(self):
        from dataclasses import asdict
        c=self.root/"weather.json"; c.write_text(json.dumps(asdict(Weather(2,180))))
        with patch("src.real_twin.urlopen",side_effect=OSError): self.assertIn("stale",weather("hitec-city",c,True).source)
    def test_pollution(self):
        p=Pollution([0,0,100,100],Weather(10,90),10); p.step([(50,50,{"CO2":1000,"NOx":1,"PMx":2,"CO":3})]); self.assertAlmostEqual(p.total["CO2"],.001); self.assertGreater(np.max(p.grids()["PMx"]),0); initial=p.mass["CO2"].sum(); p.step([]); self.assertLessEqual(p.mass["CO2"].sum(),initial); self.assertGreaterEqual(p.mass["CO2"].min(),0)
    def test_mock_simulator_cleanup_and_lane_restore(self):
        mock=MagicMock(); c=mock.getConnection.return_value
        c.vehicle.getIDList.return_value=[]; c.trafficlight.getIDList.return_value=[]
        c.simulation.getArrivedNumber.return_value=0; c.simulation.getDepartedNumber.return_value=0
        c.lane.getAllowed.return_value=[]; c.lane.getDisallowed.return_value=["truck"]
        routes=self.root/"routes.xml"; generate_routes(self.net,routes,0,5,1)
        with patch.dict("sys.modules",{"traci":mock}), patch("src.real_twin.binary",return_value="sumo"):
            rows=list(simulate(self.net,routes,duration=3,incidents=[{"lane":"a_0","start":0,"end":2}]))
        self.assertEqual(len(rows),3); self.assertEqual(rows[-1]["active_incidents"],[])
        c.lane.setDisallowed.assert_called_with("a_0",["truck"]); c.close.assert_called_once()
    def test_import_no_overwrite(self):
        with self.assertRaises(ValueError): import_osm(self.net,self.root,"hitec-city")
if __name__=="__main__": unittest.main()
