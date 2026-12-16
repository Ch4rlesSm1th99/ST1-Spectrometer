// ==========================================
// OPTICAL ASSEMBLY - REVISION 6
// Actual printed baffles
// Reduced enclosure height
// Integrated removable lid
// All dimensions in mm
// ==========================================

use <Box.scad>
use <Lid.scad>

$fn = 64;

// ==========================================
// PARAMETERS
// ==========================================

// Cuvette holder
holder_height = 35;
port_z = 25.05;
port_face = 28;
collar_depth = 10;

// Actual printed optical baffles
baffle_length = 49.5;
baffle_radius = 14.5;
baffle_flat_top = 9.95;
baffle_clearance = 0.2;

// Sensor positioning
sensor_pcb_y = -16.5;
sensor_z = 20.85;

// Wiring clearance
sensor_wire_clearance = 25;
sensor_outer_y = sensor_pcb_y - 10.4;

// Box dimensions and positioning
box_floor = 4;
box_recess_depth = 2;
box_inner_height = 33.4;

box_total_height = box_floor + box_inner_height;

// Align holder with locating recess
box_z = -(box_floor - box_recess_depth);

// Position lid directly on box rim
lid_z = box_z + box_total_height;


// ==========================================
// VISUALISATION CONTROLS
// ==========================================

show_holder = true;
show_baffles = true;
show_sensor = true;
show_wire_clearance = false;

// Box controls
show_box = true;
box_opacity = 0.35;

// Lid controls
show_lid = true;
lid_opacity = 0.35;

// Lift lid for exploded assembly view
lid_explode = 0;


// ==========================================
// COMPONENT MODULES
// ==========================================

// Cuvette holder
module holder() {

    rotate([90, 0, 0])
        import(
            "cuvette_box.stl",
            convexity=10
        );
}


// Actual printed optical baffle
module baffle(angle) {

    rotate([0, 0, angle])

        translate([
            port_face
            - collar_depth
            + baffle_clearance
            + baffle_length/2,
            0,
            port_z
        ])

            rotate([0, 0, 180])

                import(
                    "assorted dimensions.stl",
                    convexity=10
                );
}


// AS7343 spectral sensor
module sensor() {

    translate([
        0,
        sensor_pcb_y,
        sensor_z
    ])

        rotate([180, 0, 0])

            import(
                "AS7343.stl",
                convexity=10
            );
}


// Reserved space behind sensor
module wire_clearance() {

    translate([
        -12,
        sensor_outer_y - sensor_wire_clearance,
        0
    ])

        cube([
            24,
            sensor_wire_clearance,
            holder_height
        ]);
}


// ==========================================
// OPTICAL ASSEMBLY
// ==========================================

// Cuvette holder
if (show_holder)
    color("LightGray")
        holder();


// Scatter LED baffle
if (show_baffles)
    color("SlateGray")
        baffle(180);


// Main LED baffle
if (show_baffles)
    color("DimGray")
        baffle(90);


// Spectral sensor
if (show_sensor)
    color("SeaGreen")
        sensor();


// Optional wiring clearance
if (show_wire_clearance)
    color("Orange", 0.25)
        wire_clearance();


// ==========================================
// ENCLOSURE ASSEMBLY
// ==========================================

if (show_box)

    color("Gray", box_opacity)

        translate([0, 0, box_z])

            box();


// ==========================================
// LID ASSEMBLY
// ==========================================

if (show_lid)

    color("DarkOrange", lid_opacity)

        translate([
            0,
            0,
            lid_z + lid_explode
        ])

            lid();