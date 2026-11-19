# 🏗️ Mechanical Assembly Guide — Cardboard Prototype

This guide shows how to build the AI Smart Dustbin body using **cardboard** and common household materials.

---

## Materials Needed

| Material | Quantity | Approx. Cost |
|----------|----------|-------------|
| Large cardboard box (40×40×50 cm) | 1 | ₹0 (recycled) |
| Smaller cardboard pieces | Several | ₹0 (recycled) |
| Thick cardboard tube or funnel shape | 1 | ₹0 (make from cardboard) |
| Hot glue gun + glue sticks | 1 | ₹100-150 |
| Scissors / craft knife | 1 | Available |
| Ruler / measuring tape | 1 | Available |
| Tape (packing tape or duct tape) | 1 roll | ₹50 |
| Marker pen | 1 | Available |

**Total cost: ₹100-200** (if you need to buy hot glue gun)

---

## Dimensions

```
Overall Dustbin: 40 cm × 40 cm × 50 cm (W × D × H)

Top Section (Input + Camera): 10 cm height
Middle Section (Servo + Chute): 10 cm height  
Bottom Section (Compartments): 30 cm height

Each Compartment: ~18 cm × 18 cm × 30 cm
(accounting for divider walls)
```

---

## Step-by-Step Construction

### Step 1: Prepare the Main Box

1. Take a large cardboard box approximately **40 × 40 × 50 cm**.
2. Remove the top flaps (keep them — you'll use them later).
3. The box should stand upright with the open end at the top.

```
    ┌──────────────┐ ← Open top (removed flaps)
    │              │
    │              │ 50 cm
    │              │
    │              │
    └──────────────┘
      40 cm × 40 cm
```

### Step 2: Create Four Compartments

1. Cut two pieces of cardboard:
   - Piece A: 40 cm wide × 30 cm tall (vertical divider, left-right)
   - Piece B: 40 cm deep × 30 cm tall (vertical divider, front-back)

2. Cut a slot in the middle of each piece (halfway through) so they interlock:
   - Piece A: slot from top, going down 15 cm
   - Piece B: slot from bottom, going up 15 cm

3. Slide them together to form a **cross-shaped divider**.

4. Insert the divider into the bottom of the box. It should create 4 equal compartments.

5. Hot glue the divider to the box walls for stability.

```
    TOP VIEW (looking down into the box)
    
    ┌────────┬────────┐
    │        │        │
    │ PLASTIC│ORGANIC │
    │  (1)   │  (2)   │
    │        │        │
    ├────────┼────────┤
    │        │        │
    │  PAPER │ METAL  │
    │  (3)   │  (4)   │
    │        │        │
    └────────┴────────┘
```

### Step 3: Create the Platform (above compartments)

1. Cut a cardboard piece **40 × 40 cm** to serve as a platform.
2. Cut a **circular hole** (diameter ~12 cm) in the center. The chute will go through here.
3. Place this platform **30 cm from the bottom** (on top of the compartment dividers).
4. Glue or tape it in place.

```
    SIDE VIEW
    
    ┌──────────────────┐
    │                  │ ← Open top
    │   (Servo area)   │ 10 cm
    │                  │
    ├─────────○────────┤ ← Platform with hole
    │    │        │    │
    │    │ Compt. │    │ 30 cm
    │    │        │    │
    └────┴────────┴────┘
```

### Step 4: Build the Chute

The chute is a simple **angled tube** that the servo rotates to point at different compartments.

1. Cut a piece of cardboard **15 cm × 20 cm**.
2. Roll it into a half-tube (open on top like a slide/channel).
3. The chute should be about **10 cm long** and slope downward.
4. The top end attaches to the servo horn (the white plastic arm).
5. The bottom end hangs through the hole in the platform, pointing at a compartment.

```
    CHUTE (side view)
    
    ━━━━━━━━┓
            ┃  ← Item slides down
            ┃
            ┗━━━ → Into compartment
    
    Width: ~8-10 cm (wide enough for items)
    Length: ~10-12 cm
```

**To make the chute:**

```
    Flat cardboard:
    ┌────────────────────┐
    │                    │  15 cm
    │                    │
    └────────────────────┘
           20 cm
    
    Fold up the sides to make a U-shaped channel:
    
    ┌┐          ┌┐
    ││          ││  ← Folded-up walls (4-5 cm each side)
    ││__________││
    └────────────┘
       10 cm channel
```

### Step 5: Mount the Servo

1. Place the servo motor **centered on the platform**, directly above the hole.
2. The servo shaft should point **downward** through the hole.
3. Hot glue or tape the servo body securely to the platform.
4. Attach the servo horn to the top of the chute.
5. When the servo rotates, the chute should swing and point to each of the 4 compartments.

```
    TOP VIEW (platform)
    
    ┌──────────────────────┐
    │                      │
    │      ┌──────┐        │
    │      │ Servo │        │
    │      │  ⊙   │        │
    │      └──┼───┘        │
    │         │ ← Chute    │
    │    ○────┼────○       │  ← The chute rotates
    │         │            │
    │    ○    ●    ○       │  ← ● = center hole
    │                      │
    └──────────────────────┘
    
    ○ = Approximate compartment center positions
```

### Step 6: Create the Input Area

1. Using the leftover top flaps or new cardboard, create a **funnel/hopper** at the top.
2. The opening should be about **15 × 15 cm** for placing waste items.
3. Below the opening, create a small platform where items land before sliding into the chute.
4. The ultrasonic sensor sits at the front of this opening.

```
    TOP VIEW (input area)
    
    ┌──────────────────────┐
    │  ┌──────────────┐    │
    │  │   Input      │    │
    │  │   Opening    │    │
    │  │  15×15 cm    │    │
    │  │   ┌────┐     │    │ ← HC-SR04 sensor
    │  │   │SNSR│     │    │
    │  │   └────┘     │    │
    │  └──────┬───────┘    │
    │         │ ↓          │
    │    (to chute)        │
    └──────────────────────┘
```

### Step 7: Mount the Camera (Phone)

1. Create a small shelf/bracket above the input opening.
2. The phone should face **downward**, looking at the input area.
3. Use tape or a phone clip to hold the phone securely.
4. Ensure the camera has a clear view of the entire input area.
5. Good lighting is important — consider placing near a window or adding an LED.

```
    SIDE VIEW (complete)
    
    📱 ← Phone (camera facing down)
    ┌──────────────────────┐
    │  ━━━ Input ━━━       │ ← Opening + sensor
    │     \  ⚙️  /         │ ← Servo + chute
    │  ┌───┴────┴───┐      │ ← Platform
    │  │   │    │   │      │
    │  │ 1 │  2 │   │      │ ← Compartments
    │  │   │    │   │      │
    │  │───┼────┤   │      │
    │  │ 3 │  4 │   │      │
    │  │   │    │   │      │
    │  └───┴────┴───┘      │
    └──────────────────────┘
```

### Step 8: Wire Management

1. Run the servo wire down through a small notch in the platform edge.
2. The ultrasonic sensor wires go through the top of the box.
3. Run all wires to one side where the ESP32 + breadboard sit.
4. Mount the ESP32 and breadboard on the **outside** of the box for easy access.
5. The LM2596 module should also be mounted outside, away from waste.

---

## ⚠️ Important Notes

- **Reinforce** the platform and chute with extra layers of cardboard or tape for durability.
- The chute must be **smooth** so items slide easily. Line it with packing tape if needed.
- Leave the **back or side of the box openable** so you can empty the compartments.
- Label each compartment clearly: **PLASTIC**, **ORGANIC**, **PAPER**, **METAL**.
- This is a **prototype** — the final version could use wood, acrylic, or 3D-printed parts.

---

## Servo Angle ↔ Compartment Mapping

After assembly, calibrate the servo so each angle points the chute at the correct compartment:

| Compartment | Position | Default Angle |
|-------------|----------|---------------|
| PLASTIC | Front-Left | 20° |
| ORGANIC | Front-Right | 70° |
| PAPER | Back-Right | 120° |
| METAL | Back-Left | 170° |
| HOME | Center | 90° |

Use `./run.sh test-servo` to send commands and adjust angles until the chute aligns correctly.

---

## Expansion Ideas

1. **Add LEDs** — Different colored LEDs above each compartment.
2. **Add a buzzer** — Beep on successful classification.
3. **Transparent front** — Use clear plastic to see inside compartments.
4. **Fill-level sensors** — Add more HC-SR04 sensors inside each compartment.
5. **Battery powered** — Use a power bank for portable operation.
