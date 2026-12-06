// Undervisited Radar
// ------------------
// Given one snapshot of games, pick up to 10 games with fewer than 25,000
// lifetime visits that are most likely to cross 100,000 visits within the
// next 30 days, ordered by that likelihood.
//
// Approach (all parameters fitted offline on the 12 public practice
// snapshots; nothing is learned at run time):
//
//   1. Each eligible game is summarized by 58 features built from its
//      daily-visit history: least-squares slopes of log(daily visits) over
//      several trailing windows, a 3-day slope and acceleration terms,
//      fit-quality (R^2) and growth-consistency measures, spike/fade shape
//      statistics, and mechanistic 30-day projections that extrapolate the
//      recent level under different persistence assumptions (growth held
//      for a staying-power-dependent number of days, then flat; or growth
//      decaying exponentially). Staying power is proxied by the game's
//      favorites share and average session length. Week-level context
//      (platform drift measured on established games) is added as features.
//
//   2. Two linear models score every game: a ridge regression predicting
//      log(future 30-day visits / visits still needed) and a logistic
//      regression on the breakout label. Each model's raw score is mapped
//      through a Platt calibration fitted on leave-one-snapshot-out
//      predictions; the two probabilities are averaged with weights 1:2
//      and recalibrated once more.
//
//   3. Two week-level models look at the snapshot as a whole: a ridge
//      model estimates the expected number of breakouts from platform
//      drift, the eligible games' growth distribution and aggregates of
//      the per-game probabilities, and a logistic model estimates the
//      probability that no game breaks out at all, driven by drift and by
//      how far the strongest game's logit stands above the median game's.
//
//   4. The final list length (0..10) is chosen by seeded Monte Carlo
//      simulation of the exact scoring rule. In each simulation, with
//      probability P(no breakouts) the breakout set is empty (only an
//      empty list scores); otherwise breakouts are drawn from the
//      per-game probabilities after a logit shift that matches the
//      conditional expected count. A candidate list earns the mean pass
//      indicator over the score bars 0.2 / 0.4 / 0.6. The length with the
//      highest expected value wins; ties go to the shorter list.
//
// The program is deterministic: the Monte Carlo uses a fixed-seed LCG.

import fs from 'node:fs';
import path from 'node:path';

const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------------------------------------------------------------------------
// Fitted constants
// ---------------------------------------------------------------------------

// Feature names, in the order every coefficient vector below expects.
const KEYS = [
  'logLevelNeed', 'logLastNeed', 'logFlat', 'logP7', 'logP14', 'logPStay',
  'logP30', 'logPDec', 'logPAll', 'mech', 's5', 's7', 's10', 'sAll',
  'sRaw7', 's7Rel', 's10Rel', 'accel', 's7xStay', 'r2', 'r2xS7', 'growth3',
  'growthFirst', 'upFrac', 'maxShare', 'dropPeak', 'sincePeak', 'cv',
  'spikeLast', 'sustainedPeak', 'favShare', 'logFav', 'sess', 'stay',
  'stayX', 'logVisits', 'logNeeded', 'ageLog', 'isNew', 'histLen',
  'last3log', 'levelVsAvg', 'sumVsNeed', 'wkDrift', 'wkDrift7', 'wkMedS7',
  'wkFracGrow', 's3', 'accel3', 'upFrac7', 's7xHist', 'g3xr2', 's5xr2',
  'lastJump', 'r27', 'r27xS7', 'stayGrowth', 's3xStay',
];

// Standardization statistics over the practice games (shared by both
// per-game models).
const MU = [
  -3.3292982008828518, -3.354593687855249, -3.358445074091521,
  -3.1871645947015637, -3.0137667605868166, -2.867438876478929,
  -2.695290600910628, -3.0324653900937126, -3.0619886568672516,
  0.12489308332620193, 0.006258876493196661, 0.011836121633908426,
  0.01778756385884979, 0.014192374611056336, 0.015049483247977329,
  0.003800422273065817, 0.00975186449800707, -0.01152868736565304,
  0.018450242305968964, 0.35622873420232465, 0.011652635558989804,
  0.023392982722904805, 0.15554827650811284, 0.5022293286164273,
  0.20590270507484632, 0.34196520150412824, 0.3901996927803376,
  0.2572718630031455, 0.1079464440101967, -0.32123629762396666,
  0.052467210006016916, -3.0616549225372816, 1.3718150537634402,
  1.1862210885535718, 0.8678214957649806, 8.067830469540134,
  11.446982157075968, 3.5727746340272803, 0.2679569892473118,
  0.8522580645161282, 4.7433261209113535, -0.010389921978221531,
  -4.3940187434498466, 0.08035699360842692, 0.07177560447725255,
  0.02269632456754448, 0.305376344086024, -0.004414997573626954,
  -0.016251119207535424, 0.4918494623655913, 0.012026629194271252,
  0.03593038544615873, 0.010294030480249673, -0.02480106013118144,
  0.3615573727948179, 0.0035519185456197163, 0.04288266885961631,
  -0.0006769331803760097,
];
const SD = [
  1.558561273846008, 1.5521070397836094, 1.6002400127872567,
  1.8631337608904053, 2.221527976637052, 2.5721575420139198,
  2.8104142973731556, 2.181804373843922, 2.0559121338900055,
  0.2661491656918631, 0.17207993602761937, 0.14074202028949803,
  0.10796297850576714, 0.09799173661706027, 0.15001608481030038,
  0.13869834268597084, 0.10524664849652282, 0.13739687623333394,
  0.19279167041618475, 0.3222121207000195, 0.07643094106266668,
  0.49913603496954995, 0.7564148833521614, 0.20034663946146303,
  0.18319944135857952, 0.23465751770039922, 0.3365850778841577,
  0.21948963744828565, 0.5193747023629335, 0.40637434915084175,
  0.029846974926636672, 0.568158446343207, 0.7252476449048622,
  0.62285776055506, 0.8428996265822383, 1.3035607898878436,
  0.07147674885333805, 1.5817431155028097, 0.4428950678894841,
  0.2876971381497669, 1.4920636638531017, 0.37501711613019195,
  1.5143282153832687, 0.18642423612971254, 0.1426384691376341,
  0.19982509867390646, 0.11339108280479245, 0.2160560800029754,
  0.21436134001857735, 0.2322156977155992, 0.12190648010626941,
  0.2640585484879625, 0.08766617630470654, 0.20432194593303854,
  0.31875357842945756, 0.09708769050483711, 0.7113378659945259,
  0.2932019863446027,
];

// Ridge model: intercept first, then one weight per feature; pa/pb are its
// Platt calibration (probability = sigmoid(pa * score + pb)).
const RIDGE = {
  w: [
    -2.9725646761793074, 0.25238992963187884, 0.25679394788642007,
    -0.032238647769334265, 0.01597481281965083, -0.04314483689707362,
    -0.07842953384455323, -0.2819204776705136, -0.220707421416683,
    0.20204378001629303, 0.4556459760290521, -0.08373898718702769,
    -0.10891827788608124, -0.1317723114054753, 0.3709155957711978,
    0.1276918097229765, -0.11714783647495705, -0.1431467782525158,
    -0.0825930790571087, 0.006097210564047098, 0.049008793640734,
    -0.04110955292282008, -0.007770247240212704, 0.07407776618748191,
    0.06266568926794326, 0.13890581494492124, -0.11065108219557461,
    0.02096897557698665, -0.21293757732225077, -0.09933638595890941,
    0.1716738464896808, -0.023079148782152743, 0.07227004548484778,
    0.01450304641527524, 0.006245310354150674, 0.007124129878008335,
    -0.15523840635094702, -0.10515888052657446, -0.0033128497480105455,
    0.030585680179782863, 0.22998582410542176, 0.5062254434412796,
    0.0532358651343843, 0.09086102946742104, 0.049287169483007584,
    -0.07405383618628357, 0.021456234427643748, 0.041681644483249354,
    -0.014507992396075883, -0.022464484166968904, 0.04553450180782308,
    -0.22231229105483566, 0.12369675670934072, 0.012574293940165005,
    0.12391779424565387, 0.010651331328654147, 0.1646280567417303,
    0.036992248387612586, 0.0524514547041646,
  ],
  pa: 2.1359338471271263,
  pb: 0.59842019704189,
};

// ---------------------------------------------------------------------------
// Numeric helpers
// ---------------------------------------------------------------------------

function mean(xs) {
  let s = 0;
  for (const x of xs) s += x;
  return xs.length ? s / xs.length : 0;
}

function clamp(x, lo, hi) {
  return x < lo ? lo : x > hi ? hi : x;
}

function sigmoid(z) {
  return 1 / (1 + Math.exp(-clamp(z, -30, 30)));
}

function logit(p) {
  const q = clamp(p, 1e-6, 1 - 1e-6);
  return Math.log(q / (1 - q));
}

// ---------------------------------------------------------------------------
// Series helpers (daily-visit histories)
// ---------------------------------------------------------------------------

// Least-squares fit of log(daily + 2) against day index over the last
// `win` days; returns both slope and R^2.
function logFit(daily, win) {
  const tail = daily.slice(-win);
  const n = tail.length;
  if (n < 2) return { slope: 0, r2: 0 };
  const ys = tail.map(v => Math.log(v + 2));
  const mx = (n - 1) / 2;
  const my = mean(ys);
  let sxy = 0;
  let sxx = 0;
  for (let i = 0; i < n; i++) {
    sxy += (i - mx) * (ys[i] - my);
    sxx += (i - mx) * (i - mx);
  }
  const slope = sxx ? sxy / sxx : 0;
  let r2 = 0;
  if (n >= 3) {
    const intercept = my - slope * mx;
    let ssRes = 0;
    let ssTot = 0;
    for (let i = 0; i < n; i++) {
      const fit = intercept + slope * i;
      ssRes += (ys[i] - fit) ** 2;
      ssTot += (ys[i] - my) ** 2;
    }
    r2 = ssTot > 1e-9 ? clamp(1 - ssRes / ssTot, -1, 1) : 0;
  }
  return { slope, r2 };
}

function logSlope(daily, win) {
  return logFit(daily, win).slope;
}

function logR2(daily, win) {
  return logFit(daily, win).r2;
}

// Damp one-day spikes: any day above 2.2x the mean of its neighbours
// (plus a small constant) is pulled down to that cap. Real level shifts
// survive because both neighbours rise with them.
function dampSpikes(daily) {
  const out = daily.slice();
  for (let i = 0; i < daily.length; i++) {
    const neighbours = [];
    if (i > 0) neighbours.push(daily[i - 1]);
    if (i < daily.length - 1) neighbours.push(daily[i + 1]);
    if (!neighbours.length) continue;
    const cap = 2.2 * mean(neighbours) + 20;
    if (daily[i] > cap) out[i] = cap;
  }
  return out;
}

// Total visits over the next 30 days if the daily level compounds at
// rate g for the first D days and then stays flat.
function projectHold(level, g, days) {
  const gg = clamp(g, -0.06, 0.4);
  let total = 0;
  for (let t = 1; t <= 30; t++) {
    total += level * Math.pow(1 + gg, Math.min(t, days));
  }
  return total;
}

// Total visits over the next 30 days if the growth rate itself decays
// exponentially with time constant tau (the level approaches an
// asymptote instead of compounding forever).
function projectDecay(level, g, tau) {
  const gg = clamp(g, -0.06, 0.45);
  let total = 0;
  for (let t = 1; t <= 30; t++) {
    total += level * Math.exp(gg * tau * (1 - Math.exp(-t / tau)));
  }
  return total;
}

// A game released fewer than 14 days ago reports zeros before release;
// the effective history starts at release.
function effectiveSeries(game) {
  const daily = (game.daily_visits || []).slice();
  const age = Math.max(1, game.days_since_release || daily.length || 1);
  const eff = Math.max(1, Math.min(daily.length, age));
  return daily.slice(-eff);
}

// Snapshot-level context: how the platform as a whole is moving, plus
// how the eligible field is growing. Established games (>= 25k visits)
// give the drift; eligible games give the growth distribution.
function weekContext(games) {
  const established = games.filter(g => g.visits >= 25000);
  const totals = new Array(14).fill(0);
  for (const g of established) {
    const d = (g.daily_visits || []).slice(-14);
    const offset = 14 - d.length;
    d.forEach((v, i) => { totals[offset + i] += v; });
  }
  const drift = logSlope(totals, 14);
  const drift7 = Math.log((mean(totals.slice(-7)) + 1) / (mean(totals.slice(0, 7)) + 1));
  const eligible = games.filter(g => g.visits < 25000);
  const slopes = eligible
    .map(g => logSlope(dampSpikes(effectiveSeries(g)), 7))
    .sort((a, b) => a - b);
  const medS7 = slopes.length ? slopes[Math.floor(slopes.length / 2)] : 0;
  const fracGrow = eligible.length
    ? slopes.filter(v => v > 0.04).length / eligible.length
    : 0;
  return { drift, drift7, medS7, fracGrow };
}

// ---------------------------------------------------------------------------
// Per-game features
// ---------------------------------------------------------------------------

// Build the 58-feature description of one eligible game. `wk` is the
// snapshot context from weekContext(). Returns an object keyed by KEYS.
function gameFeatures(game, wk) {
  const visits = game.visits || 0;
  const raw = effectiveSeries(game);
  const n = raw.length;
  const age = Math.max(1, game.days_since_release || n || 1);
  const daily = dampSpikes(raw);

  // Recent levels.
  const level3 = mean(daily.slice(-3)); // mean of the last 3 days
  const lastDay = daily[n - 1] || 0;
  const prior3 = n >= 6 ? mean(daily.slice(-6, -3)) : mean(daily.slice(0, Math.max(1, n - 3)));
  const first3 = mean(daily.slice(0, 3));

  // What breakout requires: reach 100k lifetime visits within 30 days.
  const needed = Math.max(1, 100000 - visits);
  const needPerDay = needed / 30;

  // Growth slopes over several windows (log scale, spike-damped), plus
  // the raw 7-day slope for contrast.
  const s3 = logSlope(daily, 3);
  const s5 = logSlope(daily, 5);
  const s7 = logSlope(daily, 7);
  const s10 = logSlope(daily, 10);
  const sAll = logSlope(daily, n);
  const sRaw7 = logSlope(raw, 7);
  const fitR2 = logR2(daily, 10);
  const fitR27 = logR2(daily, 7);

  // Daily growth rates implied by the slopes.
  const g7 = Math.exp(clamp(s7, -0.3, 0.5)) - 1;
  const g10 = Math.exp(clamp(s10, -0.3, 0.5)) - 1;
  const gAll = Math.exp(clamp(sAll, -0.3, 0.5)) - 1;

  // Shape of the history: peak concentration and fade since the peak.
  const sumDaily = raw.reduce((s, x) => s + x, 0);
  const peak = Math.max(...raw, 0);
  const maxShare = sumDaily > 0 ? peak / sumDaily : 0;
  const peakIdx = raw.indexOf(peak);
  const dropPeak = peak > 0 ? (peak - level3) / peak : 0;
  const sincePeak = n - 1 - peakIdx;
  const top3Mean = mean([...daily].sort((a, b) => b - a).slice(0, 3));

  // Volatility of the last week and the size of the latest jump.
  const week = daily.slice(-7);
  const weekMean = mean(week);
  const weekSd = Math.sqrt(mean(week.map(v => (v - weekMean) ** 2)));
  const cv = weekMean > 0 ? weekSd / weekMean : 0;
  const spikeLast = prior3 > 0 ? lastDay / Math.max(1, prior3) : 0;

  // Staying power: games whose visitors favorite them and stay longer
  // hold their growth longer.
  const favShare = visits > 0 ? (game.favorites || 0) / visits : 0;
  const sess = game.avg_session_min || 0;
  const stay = clamp(favShare * 8, 0, 1.5) + clamp((sess - 4) / 10, -0.5, 1.2);
  const holdDays = clamp(3 + 14 * stay, 3, 30);
  const decayTau = 3 + 9 * stay;

  // Mechanistic 30-day projections under different persistence stories.
  const pFlat = level3 * 30;
  const p7 = projectHold(level3, g7, 7);
  const p14 = projectHold(level3, g7, 14);
  const pStay = projectHold(level3, g7, holdDays);
  const p30 = projectHold(level3, g10, 30);
  const pDec = projectDecay(level3, g7, decayTau);
  const pAll = projectHold(level3, gAll, 14);
  const logPStay = Math.log((pStay + 1) / needed);

  // Consistency: fraction of day-over-day moves that are non-decreasing,
  // over the whole history and over the last week.
  const upFrac = n > 1
    ? daily.slice(1).filter((v, i) => v >= daily[i]).length / (n - 1)
    : 0;
  const upFrac7 = week.length > 1
    ? week.slice(1).filter((v, i) => v >= week[i]).length / (week.length - 1)
    : 0;

  const growth3 = Math.log((level3 + 2) / (prior3 + 2));
  const drift = wk ? wk.drift : 0;
  const drift7 = wk ? wk.drift7 : 0;

  return {
    // Level and projections, each as a log ratio against what is needed.
    logLevelNeed: Math.log((level3 + 1) / needPerDay),
    logLastNeed: Math.log((lastDay + 1) / needPerDay),
    logFlat: Math.log((pFlat + 1) / needed),
    logP7: Math.log((p7 + 1) / needed),
    logP14: Math.log((p14 + 1) / needed),
    logPStay,
    logP30: Math.log((p30 + 1) / needed),
    logPDec: Math.log((pDec + 1) / needed),
    logPAll: Math.log((pAll + 1) / needed),
    mech: sigmoid(logPStay * 1.5),
    // Slopes, drift-relative slopes, acceleration, fit quality.
    s5,
    s7,
    s10,
    sAll,
    sRaw7,
    s7Rel: s7 - drift,
    s10Rel: s10 - drift,
    accel: s5 - s10,
    s7xStay: s7 * stay,
    r2: fitR2,
    r2xS7: fitR2 * s7,
    growth3,
    growthFirst: Math.log((level3 + 2) / (first3 + 2)),
    upFrac,
    // History shape.
    maxShare,
    dropPeak,
    sincePeak: sincePeak / 14,
    cv: clamp(cv, 0, 3),
    spikeLast: clamp(Math.log(spikeLast + 0.1), -2, 3),
    sustainedPeak: Math.log((level3 + 2) / (top3Mean + 2)),
    // Engagement / staying power.
    favShare: clamp(favShare, 0, 0.4),
    logFav: Math.log(favShare + 0.002),
    sess: clamp(sess, 0, 30) / 10,
    stay,
    stayX: favShare * sess,
    // Scale and age.
    logVisits: Math.log(visits + 10),
    logNeeded: Math.log(needed),
    ageLog: Math.log(age),
    isNew: age <= 14 ? 1 : 0,
    histLen: n / 14,
    last3log: Math.log(level3 + 2),
    levelVsAvg: Math.log((level3 + 2) / (sumDaily / Math.max(1, n) + 2)),
    sumVsNeed: Math.log((sumDaily + 1) / needed),
    // Snapshot context.
    wkDrift: drift * 10,
    wkDrift7: drift7,
    wkMedS7: wk ? wk.medS7 * 10 : 0,
    wkFracGrow: wk ? wk.fracGrow : 0,
    // Short-window growth consistency (the F6 additions): 3-day slope,
    // its acceleration over the 7-day slope, last-week up-fraction,
    // slope x history length, and growth x fit-quality interactions.
    s3,
    accel3: s3 - s7,
    upFrac7,
    s7xHist: s7 * Math.min(n, 14) / 14,
    g3xr2: growth3 * fitR2,
    s5xr2: s5 * fitR2,
    lastJump: Math.log((lastDay + 2) / (level3 + 2)),
    r27: fitR27,
    r27xS7: fitR27 * s7,
    stayGrowth: stay * growth3,
    s3xStay: s3 * stay,
  };
}

// Logistic model on the breakout label (same layout as RIDGE).
const LOGIT = {
  w: [
    -5.372108639212343, 0.20828685825008808, 0.24963742867541322,
    0.2058069691585779, 0.11169942931773953, 0.041437296917414795,
    -0.029552116364732785, 0.0674454427994536, 0.006766522422698888,
    0.27451828071097434, 0.48574142102022505, -0.0952423736452304,
    -0.120119388462648, 0.013778407667677179, 0.31442787657431165,
    -0.1392798497930097, -0.132827547365303, 0.0013730152617883688,
    -0.14090915525436493, -0.206442968666095, 0.05798154573471015,
    0.05283236288637845, -0.01850618801593554, 0.20808466925618185,
    -0.15498927547867136, 0.1837445118745191, -0.4764329436425829,
    0.04035397050574445, -0.4459778266108989, 0.003744221561129035,
    0.2820737194146198, 0.07827477829953111, 0.3453662370081116,
    0.19643954305416947, 0.22008252483514038, -0.044192929608332286,
    0.07158127098670992, 0.033271753683227476, -0.20861868238754885,
    -0.20948743510444648, 0.08784813253041204, 0.21611392648944833,
    0.24491480707828792, 0.13033516409102847, 0.08137972325562959,
    -0.1257827066492298, 0.33839051362737066, 0.4678335861767805,
    -0.020876541576436015, 0.036843792453786044, 0.048706275159056754,
    -0.2107342428410937, 0.22237291959323682, -0.05528471589507526,
    0.3120015457597864, 0.0017519477184591156, 0.11829972646466128,
    -0.07926118583107326, -0.052631187128975535,
  ],
  pa: 1.06900593982927,
  pb: -0.5632996808728482,
};

// Final recalibration of the blended ensemble probability.
const ENS = { a: 1.0747371448197938, b: 0.13397709419968135 };

// Week-level models. The count model (keys/mu/sd/wc) predicts the
// expected number of breakouts; the none model (nkeys/nmu/nsd/wn)
// predicts P(no breakouts). Both are linear in standardized aggregates.
const WEEK = {
  keys: [
    'drift', 'drift7', 'medS7', 'fracGrow', 'top5mean', 'nProjPos',
    'fracProjPos', 'pSum', 'pTop5', 'pCnt30',
  ],
  mu: [
    0.008141391932260498, 0.07267992585442669, 0.0023871599506032955,
    0.30710929350070654, 5.647682831293596, 18.916666666666668,
    0.1716774762170267, 5.666666666666668, 0.3877723308526632,
    5.666666666666667,
  ],
  sd: [
    0.018348194034203666, 0.1413508231441324, 0.01974175100792061,
    0.11201966767847504, 0.6407677909262921, 7.364988496634299,
    0.05182282706537679, 5.025483786627105, 0.2063515684255682,
    6.497862896539309,
  ],
  wc: [
    5.666666666666667, 0.5691402112340285, -0.36269103441093564,
    1.3510548000719937, 1.2250436170568135, 0.1319973930721767,
    0.30653140782117044, -1.0337495095954672, 0.8219880571975647,
    1.227139418577193, 1.3113424272168692,
  ],
  nkeys: ['drift', 'drift7', 'margin1'],
  nmu: [0.008141391932260498, 0.07267992585442669, 6.632708349924329],
  nsd: [0.018348194034203666, 0.1413508231441324, 0.46342051803178114],
  wn: [-2.4423074160567544, -1.1360301664394603, -0.8963262024747521, -1.3345865548318445],
};

// Ensemble weights (ridge : logistic), the blend between the summed
// per-game probabilities and the week count model, and the Monte Carlo
// settings.
const CFG = { wts: [1, 2], alpha: 0.45, sims: 4000, seed: 20261205 };

// ---------------------------------------------------------------------------
// Scoring machinery
// ---------------------------------------------------------------------------

// Standardize a feature object into KEYS order, winsorized at +/-5 SD.
function standardize(F) {
  return KEYS.map((k, i) => clamp((F[k] - MU[i]) / SD[i], -5, 5));
}

function linearScore(model, F) {
  const x = standardize(F);
  let s = model.w[0];
  for (let i = 0; i < x.length; i++) s += model.w[i + 1] * x[i];
  return s;
}

// Breakout probability for one game: Platt-calibrated ridge and
// logistic probabilities, averaged 1:2, then recalibrated.
function breakoutProb(F) {
  const pRidge = sigmoid(RIDGE.pa * linearScore(RIDGE, F) + RIDGE.pb);
  const pLogit = sigmoid(LOGIT.pa * linearScore(LOGIT, F) + LOGIT.pb);
  const blended =
    (CFG.wts[0] * pRidge + CFG.wts[1] * pLogit) / (CFG.wts[0] + CFG.wts[1]);
  return sigmoid(ENS.a * logit(blended) + ENS.b);
}

// Week-level predictions from snapshot aggregates.
function weekPredict(agg) {
  let count = WEEK.wc[0];
  WEEK.keys.forEach((k, j) => {
    count += WEEK.wc[j + 1] * ((agg[k] - WEEK.mu[j]) / WEEK.sd[j]);
  });
  let zNone = WEEK.wn[0];
  WEEK.nkeys.forEach((k, j) => {
    zNone += WEEK.wn[j + 1] * ((agg[k] - WEEK.nmu[j]) / WEEK.nsd[j]);
  });
  return { count: clamp(count, 0, 20), pNone: sigmoid(zNone) };
}

// Apply a common logit shift to every probability so the shifted
// probabilities sum to `target` (bisection on the shift).
function shiftToSum(probs, target) {
  if (target <= 0.03) return probs.map(p => p * 0.08);
  let lo = -7;
  let hi = 7;
  for (let it = 0; it < 50; it++) {
    const mid = (lo + hi) / 2;
    const sum = probs.reduce((a, p) => a + sigmoid(logit(p) + mid), 0);
    if (sum < target) lo = mid;
    else hi = mid;
  }
  const shift = (lo + hi) / 2;
  return probs.map(p => sigmoid(logit(p) + shift));
}

// Exact contest score of an ordered pick list against a breakout set:
// discounted gains (1/log2(rank+1)) normalized by the best achievable.
function contestScore(picks, truth) {
  if (truth.size === 0) return picks.length === 0 ? 1 : 0;
  if (picks.length === 0) return 0;
  let gain = 0;
  picks.forEach((id, i) => {
    if (truth.has(id)) gain += 1 / Math.log2(i + 2);
  });
  const m = Math.max(picks.length, Math.min(truth.size, 10));
  let ideal = 0;
  for (let i = 1; i <= m; i++) ideal += 1 / Math.log2(i + 1);
  return gain / ideal;
}

// Deterministic linear congruential generator for the Monte Carlo.
function makeRng(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

// Choose the list length (0..10) with the highest expected points.
// Simulations mix two worlds: with probability pNone nobody breaks out
// (only the empty list scores), otherwise breakouts are sampled from
// the probabilities shifted to the conditional expected count. In a
// breakout world a list earns the mean pass indicator over the score
// bars 0.2, 0.4 and 0.6. The same simulated worlds judge every length.
function chooseList(ids, probs, pNone, conditionalTarget) {
  const shifted = shiftToSum(probs, conditionalTarget);
  const order = ids
    .map((id, i) => ({ p: shifted[i], id }))
    .sort((a, b) => b.p - a.p);
  const top = order.slice(0, 10).map(o => o.id);

  const rand = makeRng(CFG.seed);
  const worlds = [];
  for (let s = 0; s < CFG.sims; s++) {
    const truth = new Set();
    if (rand() >= pNone) {
      for (const o of order) {
        if (rand() < o.p) truth.add(o.id);
      }
    }
    worlds.push(truth);
  }

  let bestLen = 0;
  let bestValue = -1;
  for (let len = 0; len <= 10; len++) {
    const picks = top.slice(0, len);
    let value = 0;
    for (const truth of worlds) {
      if (truth.size === 0) {
        value += len === 0 ? 1 : 0;
      } else {
        const score = contestScore(picks, truth);
        value += ((score >= 0.2) + (score >= 0.4) + (score >= 0.6)) / 3;
      }
    }
    value /= CFG.sims;
    if (value > bestValue) {
      bestValue = value;
      bestLen = len;
    }
  }
  return top.slice(0, bestLen);
}

// ---------------------------------------------------------------------------
// Ranking one snapshot
// ---------------------------------------------------------------------------

function rankSnapshot(input) {
  const games = (input && input.games) || [];
  const wk = weekContext(games);
  const eligible = games.filter(
    g => g && typeof g.id === 'string' && g.visits < 25000,
  );
  if (!eligible.length) return [];

  const features = eligible.map(g => gameFeatures(g, wk));
  const probs = features.map(f => breakoutProb(f));

  // Snapshot aggregates feeding the week models: projection strength
  // (logPStay distribution), probability mass, and how far the leading
  // game's logit stands above the field.
  const projDesc = features.map(f => f.logPStay).sort((a, b) => b - a);
  const probDesc = [...probs].sort((a, b) => b - a);
  const logitDesc = probs.map(p => logit(p)).sort((a, b) => b - a);
  const medianLogit = logitDesc[Math.floor(logitDesc.length / 2)] || 0;
  const agg = {
    ...wk,
    top5mean: mean(projDesc.slice(0, 5)),
    top1: projDesc[0] || -9,
    nProjPos: projDesc.filter(v => v > 0).length,
    nElig: eligible.length,
    top10mean: mean(projDesc.slice(0, 10)),
    fracProjPos: eligible.length
      ? projDesc.filter(v => v > -1).length / eligible.length
      : 0,
    pSum: probDesc.reduce((s, x) => s + x, 0),
    pTop5: mean(probDesc.slice(0, 5)),
    pTop3: mean(probDesc.slice(0, 3)),
    pTop1: probDesc[0] || 0,
    pCnt30: probDesc.filter(p => p > 0.3).length,
    pCnt50: probDesc.filter(p => p > 0.5).length,
    margin1: (logitDesc[0] || 0) - medianLogit,
    margin3: mean(logitDesc.slice(0, 3)) - medianLogit,
    elTop3: mean(logitDesc.slice(0, 3)),
  };

  const week = weekPredict(agg);
  const sumP = probs.reduce((s, x) => s + x, 0);
  // Expected breakout count: blend the summed per-game probabilities
  // with the week count model, then condition on at least one breakout
  // happening (the Monte Carlo handles the empty world separately).
  const expected = clamp(CFG.alpha * sumP + (1 - CFG.alpha) * week.count, 0, 18);
  const conditionalTarget = clamp(
    expected / Math.max(0.05, 1 - week.pNone),
    0,
    18,
  );
  return chooseList(
    eligible.map(g => g.id),
    probs,
    week.pNone,
    conditionalTarget,
  );
}

// ---------------------------------------------------------------------------
// Driver: one answer file per input file
// ---------------------------------------------------------------------------

fs.mkdirSync(OUT_DIR, { recursive: true });

// Clear stale answers child by child (the output directory itself may
// be a bind mount, so it is never removed).
try {
  for (const entry of fs.readdirSync(OUT_DIR)) {
    fs.rmSync(path.join(OUT_DIR, entry), { recursive: true, force: true });
  }
} catch {
  // A read-only or missing output directory surfaces on write below.
}

let inputFiles = [];
try {
  inputFiles = fs
    .readdirSync(IN_DIR)
    .filter(f => f.endsWith('.in'))
    .sort();
} catch {
  inputFiles = [];
}

// Fallback for a bare run whose input is a single snapshot.json.
if (!inputFiles.length) {
  try {
    if (fs.existsSync(path.join(IN_DIR, 'snapshot.json'))) {
      inputFiles = ['snapshot.json'];
    }
  } catch {
    inputFiles = [];
  }
}

for (const file of inputFiles) {
  let ranked = [];
  try {
    const input = JSON.parse(fs.readFileSync(path.join(IN_DIR, file), 'utf8'));
    ranked = rankSnapshot(input);
  } catch {
    ranked = [];
  }
  const outName = file.replace(/\.(in|json)$/, '.out');
  fs.writeFileSync(path.join(OUT_DIR, outName), JSON.stringify({ ranked }));
}
