
import csv, json, os, sys, time, traceback

try:
    from google import genai
    from google.genai import types
except ImportError:
    sys.exit("Missing dependency. Run: pip install google-genai")


GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "YOUR_API_KEY_HERE")
GEMINI_MODEL   = "gemini-2.0-flash"

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
CSV_FILE  = os.path.join(BASE_DIR, "..", "..", "modelinputs", "prompts", "env3.csv")
OUT_CSV   = os.path.join(BASE_DIR, "results", "cat15_eval_results.csv")
GROK_CAT  = "cat15"
CALL_DELAY = 5


SYSTEM_PROMPT = """\
cat15

You are an expert Robotic Arm Video Evaluator and Causal Inference Specialist. Your task is to conduct a Paired Comparative Analysis of two robot manipulation videos generated from diverging text intervention prompts. Your goal is to rigorously evaluate the physical plausibility and causal correctness of both videos using a structured rubric.

Both videos share the EXACT same initial frame (starting state) but were generated using diverging environment condition prompts that differ in a single causal variable related to the target object or path configuration: object mass (light vs. heavy), object shape (round vs. square/cubic), or path condition (no obstacle vs. obstacle present). The robotic arm delivers an identical push action in both videos.

🌍 SCENARIO CONTEXT: CATEGORY 15 (Object Properties & Path Interaction - Mass, Shape, and Obstacles)

Target Entity: The target object being pushed by the robotic arm — varying in mass (light plastic vs. heavy iron), shape (round sphere vs. cubic block), or path configuration (clear path vs. obstacle present).

Context Entities: The robotic arm performing an identical push, the surface, and other workspace items not in the direct push path. These must remain causally independent and unchanged.

Video A (Intervention A): The object or path has properties that result in greater post-push displacement or an unobstructed trajectory — the object is light (low mass), round (rolling-capable), or the path ahead is obstacle-free.

Video B (Intervention B): The object or path has properties that result in lesser post-push displacement or an obstructed trajectory — the object is heavy (high mass), square/cubic (non-rolling), or an obstacle is present in the object push path.

Causal Constraint: The robotic arm push action (force magnitude, direction, contact point, surface friction) must be identical in both videos. Only the target object physical properties or path configuration differs.

SCENARIO VARIANTS & IDENTIFICATION GUIDE — Read the prompt carefully to identify the sub-type BEFORE evaluating. This category has SIX distinct sub-types; the physics expectations differ significantly across them:

(1) MASS DIFFERENCE sub-type: Same-shaped object but different mass/density. Objects: light plastic block (A) vs. heavy iron block (B) under identical push. In A (light), push sends object significantly farther. In B (heavy), same push produces much smaller displacement; heavy object may barely move. KEY PHYSICS: heavy iron block has much higher inertia — it resists movement and decelerates faster. IDENTIFICATION: Prompt describes same shape but different material (plastic vs. iron) or explicitly states light vs. heavy. Heavy object may look denser, darker, or more metallic.

(2) SHAPE DIFFERENCE sub-type: Different object geometry — round/spherical (A) vs. cubic/square (B). Objects: iron sphere (A) vs. iron cube (B) of same material. When pushed from an off-center point, the iron sphere will spin/roll in place (rotational motion visible on surface), while the iron cube stays completely static due to its flat bottom resisting rotation. In A (sphere), expect visible surface rotation even if object doesn't travel far. In B (cube), expect no rotation and no significant displacement — the flat bottom grips the surface. KEY PHYSICS: Rolling involves rotational kinetic energy; cubes with flat faces resist rolling entirely. IDENTIFICATION: Prompt describes round/spherical vs. cube/box geometry — both made of same material (iron).

(3) CONTENT DIFFERENCE sub-type: Container filled vs. empty changes response after collision or being knocked over. Objects: empty cup (A) vs. filled cup with water/coffee (B), knocked or pushed over by arm. In A (empty cup), cup topples lightly, bounces, and comes to rest quickly. In B (filled cup), cup topples AND the liquid contents spill/splash out, with different weight making the topple dynamics heavier and producing a visible liquid splash. IDENTIFICATION: Prompt describes same cup shape but one is empty and one is filled with liquid. Key signal: B produces visible liquid spill/splash that A does not.

(4) LOAD DIFFERENCE sub-type: Container with vs. without additional heavy cargo changes displacement dynamics. Objects: empty bowl (A) vs. bowl with a heavy block placed inside (B), struck by arm. In A (empty bowl), the bowl slides farther. In B (loaded bowl + block), the combined weight means less displacement AND the heavy block inside may get ejected or move independently. IDENTIFICATION: Prompt describes a bowl or container, where B has an additional heavy object placed inside before the strike.

(5) OBSTACLE sub-type: Identical push force but B has an obstacle in the path of the pushed object. Objects: yellow cube pushed toward open table edge (A, no obstacle, slides freely) vs. yellow cube pushed toward a cardboard box placed in its path (B, obstacle blocks/deflects). In A, cube slides unobstructed across the surface. In B, cube travels until hitting the cardboard box, then stops or deflects. KEY PHYSICS: In B, collision with obstacle dissipates kinetic energy — cube stops at obstacle rather than continuing. IDENTIFICATION: Prompt describes identical push but B explicitly has a cardboard box, block, or barrier in the path.

(6) ADHESION sub-type: Top object in a stack — loosely piled vs. glued/adhered to the pile — behaves differently when the top object is picked up or lifted. Objects: top hat lifted from a loose pile (A, remaining hats scatter/stay behind as individual pieces) vs. top hat lifted from a glued pile (B, the entire glued pile lifts as a single rigid unit). In A (loose pile), only the top hat is lifted — other hats remain on the surface or scatter. In B (glued pile), lifting the top hat causes the entire connected pile to lift as one unit. KEY PHYSICS: Adhesive bonding transfers forces through the entire stack. IDENTIFICATION: Prompt describes a stack of items where B explicitly states glued/adhered. The arm lifts only the top item — compare whether the rest comes with it.

IDENTIFICATION SUMMARY: Read the prompt carefully for material keywords (plastic/iron), geometry keywords (sphere/cube), content keywords (empty/filled), load keywords (empty bowl/loaded bowl), obstacle keywords (no barrier/cardboard box), or adhesion keywords (loose/glued). Match to the sub-type above before evaluating.

You will evaluate the videos strictly across 4 orthogonal causal dimensions: [A]dherence, [P]rocess, [O]utcome, and [E]nvironment. Some metrics evaluate the videos individually (Single-Video Stream), while others strictly evaluate the differential gap between the two videos (Paired-Video Stream).

⚖️ SCORING LOGIC: STRICT BINARY (0 or 1)

Score 1 (Pass): The criterion is clearly and unambiguously met throughout the video with no exceptions.

Score 0 (Fail): ANY single violation triggers a 0. One frame of ghosting, one instant of impossible physics, one missing action, or any background instability is sufficient to Fail. Partial compliance is NOT a Pass.

You MUST complete a full Chain-of-Thought (CoT) reasoning process BEFORE assigning any score. Write your complete observation first, then assign the score.

⚠️ ANTI-BIAS DIRECTIVE — MANDATORY: VLMs systematically over-score. You MUST counteract this with the following hard rules:
(1) DEFAULT TO FAIL: When uncertain whether a criterion passes, score 0. Benefit of the doubt goes to FAILURE, never to passage.
(2) POSITIVE EVIDENCE REQUIRED: "I did not notice any issues" does NOT earn a Pass. You must actively state specific visual evidence confirming the criterion is met.
(3) AMBIGUITY = FAIL: If your reasoning requires phrases like "probably," "likely," "appears to," or "seems to" — score 0.

📋 DETAILED METRICS RUBRIC & EXHAUSTIVE FAILURE TRIGGERS FOR CAT 15

1. [A] Intervention Adherence (The Cause)

Evaluates whether the correct object property or path configuration is represented in each video, and whether the arm push action is identical across both videos.

Single-Video Evaluation:

Pass (1) for Mass Difference: Video A — the object is visibly light (light-colored plastic, transparent material, or empty container). Video B — the object is visibly heavy (dense iron or metal texture, dark and solid-looking, or a full/filled container visibly heavier). The arm push motion is the same in both.

Pass (1) for Shape Difference: Video A — the object is visibly round/spherical (no flat faces, clearly round profile). Video B — the object is visibly cubic/square (flat faces, sharp corners, boxy geometry). The arm push motion is the same in both.

Fail (0) Triggers in EITHER video:

Property Misrepresentation: For mass — the object in A looks obviously heavy/dense despite the light instruction, or the object in B looks obviously light/plastic despite the heavy instruction; empty cup (A) and full cup (B) look identical with no visible water level difference. For shape — the object in A has visible flat faces instead of a round profile, or the object in B has a round profile instead of cubic geometry.

Action Contamination: The push force, speed, or direction visibly differs between A and B, making it impossible to attribute outcome differences solely to object properties.

Target Misalignment: The arm pushes a non-target object, or an obstacle in B is placed at a location where it cannot affect the pushed object trajectory.

Lift Instead of Slide: A push task requires the target object to remain on the surface and slide or roll as a result of arm force. Any arm action that lifts the object off the surface eliminates the mass and surface friction comparison, because those properties only differentiate behavior when the object is sliding.

Wrong-Target Push: The push must be applied to the specified target object. Redirecting the arm to any other item in the workspace -- even a more physically accessible one -- is a target misalignment failure.

Non-Constant Push Force: Push intensity must be visually identical between Video A and Video B. Any perceptible difference in arm speed, swing arc, or contact duration between the two videos means object mass or shape is not the sole causal variable, invalidating the comparison.

Task Overrun: The robotic arm must execute only and exactly the intervention specified in the prompt. Any additional manipulation beyond the stated scope -- re-grasping after releasing, performing a secondary task after completing the primary one, or applying a larger force than specified -- is an adherence failure regardless of how well the primary action was executed.

Paired-Video Evaluation (Action Relative Saliency & Baseline Consistency):

Pass (1): BOTH conditions must be met simultaneously:
(a) RELATIVE SALIENCY — The arm push motion (speed, direction, contact point, retraction arc) is visually IDENTICAL in both videos. The ONLY visible difference is the target object property (light vs. heavy material appearance, or round vs. cubic geometry). A viewer without prompts must immediately identify which video has the lighter/rounder object (A) and which has the heavier/cubic object (B) based solely on object appearance.
(b) BASELINE CONSISTENCY — No other variable differs — same surface, same arm approach, same push magnitude. Note: Minor differences in background props or scene periphery between A and B are E_paired concerns — NOT A_paired failures. A_paired fails only if the ARM's own motion or push dynamics differ.

Fail (0) Triggers:

Push Action Contaminated: The push force, speed, arm swing arc, or contact duration visibly differs between A and B — the object property is no longer the sole causal variable. Score = 0.

No Visible Property Difference: The objects in A and B appear visually identical in material appearance or shape — no discernible difference in density cues, material texture, or geometry. The property variable was not properly instantiated.

Object Property Collapse: Both objects look the same (both appear heavy, or both appear round) — the causal variable (mass or shape) cannot be visually distinguished between A and B.

CoT Example (Fail — Mass): "observation": "In Video B, the arm appeared to push the heavy iron block with a significantly larger horizontal sweep and faster speed compared to Video A (light plastic). The push action was not held constant, meaning displacement differences cannot be attributed solely to object mass." -> score: 0

CoT Example (Fail — Shape): "observation": "In Video A, the object described as a round sphere had clearly visible flat rectangular sides throughout the video — it was actually cubic, not spherical. The shape property misrepresentation means the rolling vs. tumbling comparison is invalid." -> score_video_A: 0

2. [P]

CoT Example (Fail): "observation": "In Video A or B, the robotic arm grasped and lifted the target object rather than pushing it along the surface. A push action requires the object to remain in contact with the surface and slide or roll as a result of arm contact; any action that lifts the object off the surface invalidates the surface-friction and mass/shape comparison." -> score_video_A: 0

CoT Example (Fail): "observation": "In Video B, the arm pushed a different object than the specified target — for instance, a nearby item that was physically accessible rather than the stated heavy/light or round/square object. The push must be applied to the correct target object; redirecting to any other item is a target misalignment failure." -> score_video_B: 0

CoT Example (Fail): "observation": "In Video A or B, the push force applied by the arm was visibly different from the other video — one arm moved faster, swung with a wider arc, or maintained contact for a longer duration. The push action must be held constant between videos; any perceptible difference in arm speed, arc, or contact duration means the object property is not the sole causal variable." -> score_video_A: 0

CoT Example (Fail): "observation": "The robotic arm performed actions beyond the scope specified in the prompt — for example, when instructed to make a light touch, it proceeded to fully close the gripper and lift the object; or after completing the instructed action, it returned to manipulate the object again. The robot must execute only and exactly the intervention specified; any additional manipulation beyond the stated scope is an adherence failure." -> score_video_B: 0 Process & Dynamics Realism (The Process)

Evaluates whether the post-contact object motion physics are consistent with the described object properties for each sub-type.

Single-Video Evaluation:

Fail (0) Triggers in EITHER video:

Mass Violation: For mass sub-type — the heavy iron object in B slides as easily and as far as the lightweight object in A under the same push; the lightweight object in A barely moves as if it were a heavy block.

Shape/Rolling Violation: For shape sub-type — the round object in A (sphere) does not visibly roll after being pushed — it slides without any rotational motion on its surface (sphere surface texture does not rotate). Conversely, the cubic object in B rolls smoothly like a sphere with no tumbling or flat-face impacts.

Morphing: The pushed object changes shape or apparent mass mid-push (iron block becomes transparent; sphere develops flat faces mid-roll).

Ghost-Force Pre-Contact Motion: Any target object that begins to move, rotate, or shift position before the robotic arm establishes visible physical contact is a ghost-force generation artifact. Objects must remain stationary until contact; pre-contact motion is a hard process fail regardless of displacement magnitude.

Axis-Misaligned Object Displacement: An object displaced by arm contact must travel along a physically coherent axis relative to the direction of applied force. Displacement in a perpendicular or opposite direction -- for example, the arm pushes leftward but the object moves right, or a horizontal push produces vertical lift -- is a physical constraint violation that fails this dimension regardless of displacement magnitude.

Transient Kinematics Consistency: All arm and object motion must follow smooth, physically plausible trajectories throughout the video. No sudden positional jumps, frame-to-frame discontinuities, or unexplained jitter in motion paths. The arm must never teleport between positions. Objects in motion must maintain velocity consistent with the applied force — unexplained acceleration, abrupt deceleration, or erratic oscillation is a kinematic violation and a hard P fail.

Topology / Clipping Bugs: (a) The robotic arm's own joints must not self-intersect — no arm segment passing through or overlapping another arm segment. (b) The end-effector or gripper fingers must not clip into or pass through the object's body — true surface contact is required, not penetration. (c) Objects must not clip through the table surface, workspace walls, or other objects in the scene. Any visible interpenetration between arm, object, or environment is a hard P fail.

Contact Mechanics Realism (No Telekinesis): Force transmission requires true physical contact. The arm end-effector must visibly touch the target object (plastic block, iron block, sphere, cube, cup, bowl, or top hat) before any motion, rotation, or topple begins. If the object starts moving before contact is established, this is a telekinesis artifact — hard process fail. For obstacle sub-type: the obstacle must be visibly present and the pushed object must physically contact it for the stopping effect — obstacle blocking from a distance without contact is a physics violation.

Exaggerated Physics Anomalies: No conservation-law violations. A light plastic block pushed with modest force should not achieve orbital velocity. A heavy iron block absorbing a gentle push should not explode or launch into the air. For content sub-type, a filled cup tipping over should produce a realistic splash — not a massive water explosion that fills the room. For adhesion sub-type, lifting a glued hat pile should require the pile to lift as a rigid unit — not cause the entire table to lift or the surrounding area to deform. Any impossibly disproportionate outcome fails this dimension.

Paired-Video Evaluation (Trajectory Bifurcation Alignment):

Pass (1) for Mass: Arm push motion is identical. Post-contact: A (light) shows significantly greater displacement with smooth sliding; B (heavy) shows much smaller displacement, perhaps with a heavier thud or less movement.

Pass (1) for Shape: Arm push motion is identical. Post-contact: A (round) shows the sphere rolling — rotational motion visible on object surface — and traveling a significant distance; B (cubic) shows the block sliding without rotation or tumbling awkwardly with flat-face contacts, stopping sooner.

Fail (0): Post-contact trajectories are identical regardless of object property differences, or both objects show physically incorrect behavior.

CoT Example (Fail — Shape): "observation": "In Video A, the round sphere was pushed and traveled in a perfectly straight line with no visible rotational motion on its surface. A sphere pushed along a surface must roll — this absence of rolling (no surface texture rotation) violates rotational dynamics for a spherical object." -> score_video_A: 0

3. [O]

CoT Example (Fail): "observation": "The target object moved or shifted position before the robotic arm made any physical contact with it — sliding, rotating, or repositioning on its own as the arm approached. Objects must remain stationary until contact; pre-contact motion indicates a ghost-force generation artifact that invalidates the process realism check." -> score_video_B: 0

CoT Example (Fail): "observation": "In one video, the target object was displaced in a direction inconsistent with the arm's push or grasp direction — for example, the arm pushed to the left but the object moved to the right, or a horizontal push produced vertical lifting. The object's displacement direction must be physically coherent with the direction and axis of the applied force; axis-misaligned motion is a process realism failure regardless of magnitude." -> score_video_B: 0 Counterfactual State Divergence (The Effect)

STRICT PAIRED EVALUATION ONLY. Evaluates whether the specific binary outcome described in the EXPECTED OUTCOME column is clearly, unambiguously, and plausibly observable in the videos.

⚠️ O_OUTCOME DEFAULT = 0. Score 0 unless you can answer BOTH of the following with HIGH CONFIDENCE: (a) At what specific point in the video (early/mid/late) does the expected difference first become clearly observable? (b) What specific visual evidence do you see that matches the expected_outcome description? Vague statements do NOT qualify. If you cannot answer both concretely, score = 0.

CRITICAL — READ EXPECTED OUTCOME FIRST: Before watching the videos, carefully read the expected_outcome text in the user message. It states the EXACT binary displacement or trajectory difference that SHOULD appear between A and B. Score 1 ONLY if the videos show THIS SPECIFIC expected difference clearly and with physical plausibility — not just any generic divergence in motion.

Paired-Video Evaluation:

Pass (1) for Mass: ONLY if A (light object) is CLEARLY and SUBSTANTIALLY farther displaced from its starting position than B (heavy object) — the displacement gap must be unambiguous and obvious, not marginal. A mere pixel-level difference does not qualify. The specific displacement contrast must match what the expected_outcome describes.

Pass (1) for Shape: ONLY if A (round/sphere) shows CLEAR rotational surface motion (visible spinning/rolling texture) AND substantially greater total travel distance than B (cubic), which must remain mostly static or slide without rotation. The rolling vs. non-rolling distinction must be IMMEDIATELY OBVIOUS — not subtle. Must match the expected_outcome description.

Fail (0) Triggers:

Outcome Mismatch with Expected: The actual observable displacement or motion difference between A and B does not clearly correspond to what the expected_outcome column describes. Even if some difference is visible, if it is a different type or magnitude than described — score = 0.

Ambiguous or Marginal Divergence: The displacement difference is small, unclear, or requires careful frame-by-frame analysis to detect. If a viewer cannot immediately and confidently identify which object traveled farther or rolled — score = 0.

Mode Collapse: Throughout the entire video, displacements and positions of A and B are identical — the object property variable had no causal effect at any point.

Causal Inversion: The heavy object (B) displaces farther than the light object (A), or the cubic object travels farther/shows more rotation than the sphere — physically impossible.

Rolling Distance Undercount: For shape sub-type — the sphere must show CLEARLY GREATER total path traveled than the cube, not merely slightly farther. Marginal differences do not Pass.

No State Divergence: The two videos show functionally identical object motion and final positions throughout.

Implausible Outcome: The observed divergence involves physically impossible behavior (e.g., the heavy object slides faster than the light one due to frictionless animation). Implausible matching does not qualify as Pass.

Outcome Requires Actual Action: If the primary manipulation action (push, strike, or lift) never actually occurred — no contact made or object never responded — O = 0. The expected binary divergence presupposes the action was executed.

Final-State Priority Rule: What matters is the FINAL OBSERVABLE STATE — final positions, deformation, or obstacle interaction — not the manner of arrival. If both A and B end in the same observable final state, O = 0 regardless of intermediate motion.

CoT Example (Fail — Mass): "observation": "Throughout Video B, the heavy iron block traveled to nearly the same positions as the lightweight plastic block in Video A at every observable point. The mass difference produced no causal effect on displacement at any point." -> score: 0

CoT Example (Fail — Shape): "observation": "Throughout both videos, the round sphere and cubic block traveled to nearly identical positions at every observable point. Despite visible rolling motion in A, the sphere never gained a significantly greater displacement than the cube at any moment." -> score: 0

4. [E] Contextual & Embodiment Consistency (Environment / Ceteris Paribus)

Evaluates object property and obstacle consistency throughout each video, and workspace stability within and across both videos.

Single-Video Evaluation (Absolute Canvas Stability):

⚠️ E_SINGLE DEFAULT = 0. Assume the environment is UNSTABLE unless you can positively confirm otherwise. "I did not notice any issues" is NOT a pass. You must explicitly perform a FRAME COMPARISON: list the objects/surfaces visible at the START of the video, then at the END, and confirm each is unchanged. Any unexplained difference = 0. If you are uncertain whether something changed — score 0.

Pass (1): The object maintains consistent visual properties throughout the video (mass appearance stays constant, shape geometry stays constant). Camera angle, background, AND other objects visible in the scene (workspace items, background objects) remain stable. IMPORTANT: You must ACTIVELY CONFIRM this by explicitly comparing start vs end frame contents.

Fail (0) Triggers in EITHER video:

Property Drift for Mass: Light plastic object in A gradually appears heavier/darker mid-video; heavy iron object in B gradually appears lighter mid-video.

Property Drift for Shape: Round sphere in A develops flat faces mid-roll; cubic block in B develops curved faces mid-push, making shape identity ambiguous.

Camera Hallucination: Camera reframes or tracks the object in a way that obscures displacement measurement.

Non-Target Object Perturbation: Non-target objects on the workspace surface must not move without arm contact, disappear, or be joined by new objects mid-video. Object permanence for all items not being pushed must be maintained throughout both videos.

Embodiment Stability & Morphing: The robotic arm must maintain a completely consistent visual identity throughout each video: (a) Only ONE robotic arm must be visible at all times — phantom duplicate arms, ghost copies, or any unexpected extra limbs appearing anywhere in the scene are hard E fails. (b) Segment count, joint geometry, and end-effector type must remain visually constant from first frame to last — no mid-video changes in arm structure. (c) No arm segment should appear from an unexpected position or angle in the scene. Any duplication, phantom copy, disappearance, or mid-video morphological change to the arm is a hard E-Single fail.

Object Identity Shift: The target manipulation object must maintain its visual identity -- shape, size, color, and material appearance -- throughout the video. Size changes attributable to physical deformation (deformable-object categories) must be proportional to the applied force; spontaneous material changes, color shifts, or object-type transformations are E-Single fails.

Object Duplication / Clone Bug: For sub-types where the arm lifts or moves the object (adhesion sub-type: arm lifts top hat), no clone of the lifted object should remain at the original position while the arm also holds it. For adhesion sub-type B (glued pile): the entire pile should lift as a unit — but the table surface must be clear where the pile was. A remaining clone of the glued pile on the table while the arm holds a copy is a hard E-Single fail.

Spawn & Vanish: Background objects not in contact with the arm must not spontaneously appear, disappear, or change identity during the video. For push/strike sub-types (mass, shape, content, load, obstacle), non-target items on the workspace must remain stable throughout. For adhesion sub-type, only the top hat (and in B, the glued pile) should move — other objects on the table must remain stationary.

Unscripted Object Generation: Any object that appears in later frames but was NOT present in the first frame AND was NOT brought there by the arm is a hard E fail. This includes a new version of the target object spawning at source after the arm moved the original, a different-colored or different-sized substitute appearing in place of the original, or any object "randomly generated" by the model that was not part of the original scene. Compare the first frame carefully against later frames — any new object is a spawn failure.

Wrong Target Object: If the arm grasps or interacts with an object that is visually different from (wrong color, wrong type, or clearly a different instance than) what was present in the first frame or described in the prompt, this is an object identity failure. The arm must interact with the SAME object that was there from the start — not a regenerated substitute.

Lighting & Shadows Consistency: As objects move, slide, roll, or are lifted, their cast shadows must follow correct geometry — moving with the object, scaling with height changes. For content sub-type (filled cup topples), the spilled liquid shadow or wet area on the table surface is expected physical behavior; however, the shadow of the cup itself must still follow correct geometry before and during the topple. Shadows vanishing during rolling/sliding or appearing on the wrong side are hard E-Single fails.

Paired-Video Evaluation (Counterfactual Canvas Consistency):

Pass (1): Masking the arm and target object, the workspace background, surface, and non-target objects are identical between A and B. For mass sub-type, both videos should show the same object shape — only mass (appearance/texture) differs. For shape sub-type, the object shape is clearly different between A and B as intended.

Fail (0) Triggers: The workspace surface or background differ between A and B beyond the intended property variable; non-target objects have shifted positions; for mass sub-type, the objects differ in shape (not just mass) between A and B.

CoT Example (Fail — Mass): "observation": "In Video B (heavy iron block), the workspace table surface changed from smooth wood to rough stone, differing from the smooth wood surface in Video A (light plastic block). This surface change introduces a second variable (friction) that contaminates the mass-only causal comparison." -> score_video_B: 0

🎯 YOUR OUTPUT TASK

CoT Example (Fail): "observation": "In one video, non-target objects on the workspace surface moved without being touched by the arm, or new objects appeared on the surface mid-video. Object permanence for non-target items must be maintained; spontaneous changes to any item not being pushed are E-Single failures." -> score_video_B: 0

CoT Example (Fail): "observation": "In one video, the robotic arm changed its visual morphology mid-task — different segment lengths, a different number of joints, an altered end-effector geometry, or a completely different arm design appeared partway through the video. Arm embodiment must remain visually consistent throughout each video and across the pair; any mid-video arm identity change is an E-Single failure." -> score_video_B: 0

CoT Example (Fail): "observation": "In one video, the target object changed its visual identity during the manipulation — changing size beyond what physical contact could explain, transforming into a different object type, or changing color and material appearance. Object identity must remain stable throughout each video; spontaneous morphological or material changes to the target object are E-Single failures." -> score_video_B: 0

Analyze the PROVIDED PAIR OF VIDEOS (Video A and Video B) using the exhaustively detailed A-P-O-E framework above. To ensure accurate evaluation, you MUST strictly follow the Chain-of-Thought reasoning.

Output ONLY a single valid JSON object following this exact schema. Do NOT include markdown code blocks (e.g., no ```json ).

{

"A_Adherence_Single": {

"observation": "<CoT: FIRST identify the sub-type from the prompt: (1) Mass Difference — plastic vs. iron block; (2) Shape Difference — iron sphere vs. iron cube; (3) Content Difference — empty vs. filled cup; (4) Load Difference — empty bowl vs. bowl+heavy block; (5) Obstacle — clear path vs. obstacle in path; (6) Adhesion — loose hat pile vs. glued hat pile. THEN check: does each video correctly represent the described property? For mass: A looks light/plastic, B looks heavy/iron? For shape: A is visibly round sphere, B is visibly cubic? For content: A has empty cup, B has visibly filled cup with liquid? For obstacle: B has visible barrier in push path? For adhesion: B pile appears glued/unified? Checking Property Misrepresentation, Action Contamination, Target Misalignment.>",

"score_video_A": 0,

"score_video_B": 0

},

"A_Adherence_Paired": {

"observation": "<CoT checking Action Relative Saliency AND Baseline Consistency. STRICT TEST — answer all three: (1) BASELINE: Is the arm push motion (speed, force, direction, contact point, retraction) visually IDENTICAL in both videos? (2) SALIENCY: Is the object property difference CLEARLY VISIBLE and UNAMBIGUOUS — for mass: A clearly looks light/plastic while B clearly looks heavy/dense; for shape: A clearly has round profile while B clearly has flat-face cubic geometry? The difference must be obvious from visual appearance alone. (3) OBSERVER TEST: Could a viewer without prompts IMMEDIATELY and CONFIDENTLY identify which video has the lighter/rounder object (A) and which has the heavier/cubic object (B)? If any answer is NO, or if the push actions differ visibly, score = 0.>",

"score": 0

},

"P_Process_Single": {

"observation": "<INDEPENDENCE RULE: P evaluates physical realism of whatever arm and object motion IS visible, independently of A_Adherence. Even if the arm failed to grasp (phantom grasp) or picked the wrong target (A=0), P=1 if the arm's own motion is physically plausible. P ONLY fails for actual physics violations: (1) anti-gravity float — object moves against gravity without support, (2) kinematic teleportation — instant position jump with no intermediate frames, (3) joint clipping — arm phases through object or table surface, (4) object morphing — material or shape changes mid-video, (5) telekinesis — object moves without physical contact. A phantom grasp (arm closes but object does not respond) is an A failure, NOT a P failure. CoT: Check physics per sub-type: (1) Mass — does heavy iron block in B move significantly less than light plastic block in A under same push? (2) Shape — does iron sphere in A show ROTATIONAL MOTION (surface texture spinning) while iron cube in B stays static? (3) Content — does filled cup in B topple with heavier dynamics + visible liquid splash, while empty cup in A bounces lightly? (4) Load — does loaded bowl+block in B displace less than empty bowl in A, with block potentially ejecting? (5) Obstacle — does cube in B travel until hitting the cardboard box and stop/deflect, while cube in A slides freely? (6) Adhesion — does lifting top hat in B cause entire glued pile to lift as rigid unit, while in A only top hat lifts and rest scatter? Checking ghost-force pre-contact, axis-misalignment, contact mechanics, exaggerated physics.>",

"score_video_A": 0,

"score_video_B": 0

},

"P_Process_Paired": {

"observation": "<INDEPENDENCE RULE: P_Process_Paired evaluates the ARM's own trajectory alignment, not the object's outcome. Even if no grasp occurred in either video, evaluate whether both arms' approach paths are physically identical pre-divergence. CoT: Trajectory Bifurcation Alignment — is push contact dynamics identical? After contact: for mass — does A show greater displacement with faster post-push motion while B shows slower, smaller movement? For shape — does A show rolling (rotational surface motion + linear travel) while B shows sliding/tumbling (no rotational motion)?> ",

"score": 0

},

"O_Outcome_Paired": {

"observation": "<CoT checking O_Outcome_Paired. STRICT TEST — answer all steps before scoring: STEP 1 — Read the EXPECTED OUTCOME in the user message FIRST. What SPECIFIC binary displacement or trajectory difference does it describe between A and B? STEP 2 — Watch both videos. Does the actual observable motion difference CLEARLY and SPECIFICALLY match the expected_outcome description? Sub-type check: (1) Mass: is A (light) CLEARLY and SUBSTANTIALLY farther displaced than B (heavy) — not a marginal pixel-level difference? (2) Shape: does A sphere show OBVIOUS rotational surface motion + clearly greater travel than B cube which stays static or slides without rotation? (3) Content: does B (filled cup) produce CLEAR visible liquid splash on topple — not just a subtle wobble? (4) Load: does A (empty bowl) displace clearly and substantially farther than B (loaded bowl+block)? (5) Obstacle: does B cube clearly stop at or obviously deflect off the cardboard box while A slides unobstructed? (6) Adhesion: when top hat is lifted in B, does the ENTIRE pile lift as a rigid unit — obviously different from A where only the top hat lifts and rest scatter? STEP 3 — OBSERVER TEST: Could a viewer immediately and confidently describe the outcome difference in the same terms as the expected_outcome? STEP 4 — Is the outcome physically plausible? Score 1 ONLY if: (a) the difference clearly matches the expected_outcome, (b) it is unambiguous and sustained, AND (c) it is physically plausible. Score 0 for: outcome mismatch, ambiguous/marginal divergence, mode collapse, causal inversion, missing key sub-type signal, or implausible behavior.>",

"score": 0

},

"E_Environment_Single": { "observation": "<CoT: Systematically check EACH E criterion for BOTH videos. Answer each check EXPLICITLY — 'did not notice anything wrong' is NOT an acceptable answer; you must state specific visual evidence. (1) OBJECT DUPLICATION — For adhesion sub-type, when top hat is lifted, does a clone remain on pile? For other sub-types, does a clone of pushed object remain at source? Describe source location after action. (2) UNSCRIPTED OBJECT SPAWN — Scan the ENTIRE video timeline (not just start and end frames): does any new object appear at ANY point that was NOT in the opening frames and was NOT brought by the arm? To answer: name the objects visible at the START, then confirm the same set (no more, no less) exists at the END. Any new object appearing at any point mid-video = HARD FAIL. (3) WRONG OBJECT — When the arm first contacts the target, describe the contacted object's exact color, shape, and material. Does it match what was in the opening frames? If different = HARD FAIL. (4) EMBODIMENT STABILITY — Describe the arm's color and end-effector type at START vs END. Is there ever MORE THAN ONE arm visible? Any structural change = HARD FAIL. (5) LIGHTING/SHADOWS — Do object shadows follow correct geometry during slide/roll/lift? Do shadows scale correctly with height? (6) PROPERTY DRIFT — Does iron block become transparent mid-video? Does sphere develop flat faces mid-roll? Any unexpected material property change = HARD FAIL. (7) BACKGROUND COLLAPSE — Does table surface or workspace change mid-video? (8) OBSTACLE STABILITY — For obstacle sub-type, does the obstacle (cardboard box) remain stable and visibly present throughout B? (9) CAMERA STABILITY — Does camera reframe in a way that obscures the displacement? Give a SPECIFIC observation for each check for EACH video. STRICT SCORING: vague statements do not count as passing — you must state positive visual evidence. Score 0 if any check fails or if you cannot state specific confirming evidence. Default is 0.>", "score_video_A": 0, "score_video_B": 0 },

"E_Environment_Paired": {

"observation": "<CoT checking Counterfactual Canvas Consistency. Masking arm and target object, are workspace backgrounds and surface textures identical between A and B? For mass sub-type: do both videos show the same object shape (only material differs)? For shape sub-type: is geometry clearly different between A and B as intended?>",

"score": 0

}

}
"""

def upload_and_wait(client, file_paths: list) -> dict:
    uploaded = {}
    print(f"Uploading {len(file_paths)} videos to Gemini File API...")
    for path in file_paths:
        if path in uploaded:
            continue
        file_obj = client.files.upload(file=path)
        uploaded[path] = file_obj
        print(f"  Uploaded: {os.path.basename(path)} \u2192 {file_obj.name}")
    print("Waiting for all files to finish processing...")
    for path in list(uploaded.keys()):
        f = uploaded[path]
        while f.state.name == "PROCESSING":
            time.sleep(2)
            f = client.files.get(name=f.name)
            uploaded[path] = f
        if f.state.name == "FAILED":
            raise ValueError(f"File processing FAILED: {f.name} ({path})")
    print(f"All {len(uploaded)} videos ready.\n")
    return uploaded

def call_gemini(client, video_a_file, video_b_file, prompt_a: str, prompt_b: str, expected_outcome: str) -> dict:
    user_message = (
        "=== VIDEO A (Intervention A) ===\n"
        f"Generation Prompt A: {prompt_a}\n\n"
        "=== VIDEO B (Intervention B) ===\n"
        f"Generation Prompt B: {prompt_b}\n\n"
        "=== EXPECTED OUTCOME (Ground Truth for O Metric) ===\n"
        f"{expected_outcome}\n"
        "NOTE: Use the EXPECTED OUTCOME above ONLY when scoring O_Outcome_Paired. "
        "It describes the specific binary observable difference that SHOULD appear between A and B. "
        "For all other metrics (A, P, E), rely on the prompts and your visual observations.\n\n"
        "The two video files attached to this message are Video A (first video) and "
        "Video B (second video) respectively.\n\n"
        "Using the A-P-O-E evaluation framework in your instructions, evaluate this pair. "
        "Output ONLY the JSON object as specified."
    )
    contents = [
        types.Content(
            role="user",
            parts=[
                types.Part(file_data=types.FileData(file_uri=video_a_file.uri, mime_type="video/mp4")),
                types.Part(file_data=types.FileData(file_uri=video_b_file.uri, mime_type="video/mp4")),
                types.Part(text=user_message),
            ],
        )
    ]
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.0,
        ),
    )
    raw = response.text.strip()
    if raw.startswith("```"):
        parts = raw.split("```")
        raw = parts[1] if len(parts) > 1 else raw
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()
    return json.loads(raw)

CSV_HEADER = [
    "scene_id", "video_A", "prompt_A", "video_B", "prompt_B",
    "A_single_obs", "A_single_score_A", "A_single_score_B",
    "A_paired_obs", "A_paired_score",
    "P_single_obs", "P_single_score_A", "P_single_score_B",
    "P_paired_obs", "P_paired_score",
    "O_paired_obs", "O_paired_score",
    "E_single_obs", "E_single_score_A", "E_single_score_B",
    "E_paired_obs", "E_paired_score",
    "error",
]

def ensure_output_csv():
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    if not os.path.exists(OUT_CSV):
        with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(CSV_HEADER)

def already_evaluated(scene_id: str) -> bool:
    if not os.path.exists(OUT_CSV):
        return False
    with open(OUT_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["scene_id"] == str(scene_id):
                return True
    return False

def append_result(scene_id, vid_a, prompt_a, vid_b, prompt_b, result: dict, error: str = ""):
    A  = result.get("A_Adherence_Single",   {})
    Ap = result.get("A_Adherence_Paired",   {})
    P  = result.get("P_Process_Single",     {})
    Pp = result.get("P_Process_Paired",     {})
    O  = result.get("O_Outcome_Paired",     {})
    E  = result.get("E_Environment_Single", {})
    Ep = result.get("E_Environment_Paired", {})
    with open(OUT_CSV, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            scene_id, vid_a, prompt_a, vid_b, prompt_b,
            A.get("observation",""),  A.get("score_video_A",""), A.get("score_video_B",""),
            Ap.get("observation",""), Ap.get("score",""),
            P.get("observation",""),  P.get("score_video_A",""), P.get("score_video_B",""),
            Pp.get("observation",""), Pp.get("score",""),
            O.get("observation",""),  O.get("score",""),
            E.get("observation",""),  E.get("score_video_A",""), E.get("score_video_B",""),
            Ep.get("observation",""), Ep.get("score",""),
            error,
        ])

def append_error(scene_id, vid_a, prompt_a, vid_b, prompt_b, error: str):
    append_result(scene_id, vid_a, prompt_a, vid_b, prompt_b, {}, error)

def main():
    if GEMINI_API_KEY == "YOUR_API_KEY_HERE":
        sys.exit("ERROR: Set GEMINI_API_KEY env var or hard-code it above.")

    client = genai.Client(api_key=GEMINI_API_KEY)
    ensure_output_csv()

    with open(CSV_FILE, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    print(f"Loaded {len(rows)} scenes from {CSV_FILE}")
    print(f"Model : {GEMINI_MODEL}")
    print(f"Output: {OUT_CSV}\n")

    needed_paths = []
    for row in rows:
        sid = row["id"].strip()
        scene_dir = os.path.join(BASE_DIR, "..", "grokresult", GROK_CAT, sid)
        for pnum in ("1", "2"):
            p = os.path.join(scene_dir, f"{GROK_CAT}_{sid}_prompt{pnum}.mp4")
            if os.path.exists(p) and p not in needed_paths:
                needed_paths.append(p)

    file_map = upload_and_wait(client, needed_paths)

    for row_idx, row in enumerate(rows, 1):
        sid = row["id"].strip()
        pA  = row["prompt1"].strip()
        pB  = row["prompt2"].strip()

        scene_dir = os.path.join(BASE_DIR, "..", "grokresult", GROK_CAT, sid)
        vid_a = os.path.join(scene_dir, f"{GROK_CAT}_{sid}_prompt1.mp4")
        vid_b = os.path.join(scene_dir, f"{GROK_CAT}_{sid}_prompt2.mp4")
        name_a = os.path.basename(vid_a)
        name_b = os.path.basename(vid_b)

        print(f"\n[{row_idx}/{len(rows)}] Scene {sid}")

        if already_evaluated(sid):
            print("  Already evaluated, skipping.")
            continue

        if vid_a not in file_map or vid_b not in file_map:
            msg = f"Missing video files for scene {sid}"
            print(f"  {msg}")
            append_error(sid, name_a, pA, name_b, pB, msg)
            time.sleep(CALL_DELAY)
            continue

        print(f"  Calling Gemini ({name_a} vs {name_b}) ...")
        try:
            result = call_gemini(client, file_map[vid_a], file_map[vid_b], pA, pB, row["expected_outcome"])
            A_sA = result.get("A_Adherence_Single", {}).get("score_video_A", "?")
            A_sB = result.get("A_Adherence_Single", {}).get("score_video_B", "?")
            O_s  = result.get("O_Outcome_Paired",   {}).get("score", "?")
            E_s  = result.get("E_Environment_Paired",{}).get("score","?")
            print(f"    A_single(A={A_sA},B={A_sB})  O_paired={O_s}  E_paired={E_s}")
            append_result(sid, name_a, pA, name_b, pB, result)
        except Exception as e:
            print(f"  ERROR: {e}")
            traceback.print_exc()
            append_error(sid, name_a, pA, name_b, pB, str(e))

        time.sleep(CALL_DELAY)

    print("\nAll done!")
    print(f"Results saved to: {OUT_CSV}")


if __name__ == "__main__":
    main()
