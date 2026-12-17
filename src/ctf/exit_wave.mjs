// Public TEM-view Au-on-carbon model for the 200 kV challenge geometry.
import { pathToFileURL } from "node:url";
import { join } from "node:path";
const load = name => import(pathToFileURL(join(process.env.TEMVIEW_ROOT, "js", name+".js")));
const {Sim, AP_MRAD} = await load("sim");
const {defaultState} = await load("state");
const {specState} = await load("ops");
const {transmission} = await load("physics");
const s = defaultState();
Object.assign(s, {mode:"tem", spec:"au"});
const sim = new Sim(s);
specState(s, sim, "au");
Object.assign(s, {corrector:false, fov:20, kV:200});
const dx = sim.fovA()/224;
const grid = process.argv[2] === "--grid";
for (const thickness of grid ? Array.from({length:16}, (_,i)=>10+i) : [15]) {
s.thick = thickness;
const wave = transmission(sim.maps({n:256, dx}).phase, s.kV);
console.log(JSON.stringify({thickness, dx, lam:sim.lam, cs:sim.CsA(), spread:sim.focalSpread(), conv:sim.convTEM(),
    aperture:AP_MRAD[s.objAp], re:Array.from(wave.re), im:Array.from(wave.im)}));
}
