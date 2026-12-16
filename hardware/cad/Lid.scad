// ==========================================
// OPTICAL ENCLOSURE - LID
// Revision 1
// Four M3 fastening holes
// Cuvette access opening
// All dimensions in mm
// ==========================================

module lid() {

    // ======================================
    // ENCLOSURE PARAMETERS
    // ======================================

    wall = 3;

    inner_width = 108;
    inner_length = 140;

    lid_thickness = 3;

    baffle_end = 28 + 39.78;
    led_clearance = 15;

    xmin = -baffle_end - led_clearance;
    xmax = xmin + inner_width;

    ymax = baffle_end + led_clearance;
    ymin = ymax - inner_length;


    // ======================================
    // CUVETTE OPENING
    // ======================================

    cuvette_slot = 12.5;
    cuvette_clearance = 0.4;

    opening =
        cuvette_slot + 2*cuvette_clearance;


    // ======================================
    // M3 FASTENING PARAMETERS
    // ======================================

    pillar_size = 12;
    screw_hole_d = 3.5;

    eps = 0.02;


    // ======================================
    // LID GEOMETRY
    // ======================================

    difference() {

        // Main lid plate
        translate([
            xmin-wall,
            ymin-wall,
            0
        ])
            cube([
                inner_width+2*wall,
                inner_length+2*wall,
                lid_thickness
            ]);


        // Cuvette access opening
        translate([
            -opening/2,
            -opening/2,
            -eps
        ])
            cube([
                opening,
                opening,
                lid_thickness+2*eps
            ]);


        // Four M3 screw clearance holes
        for (x = [
            xmin+pillar_size/2,
            xmax-pillar_size/2
        ])

            for (y = [
                ymin+pillar_size/2,
                ymax-pillar_size/2
            ])

                translate([
                    x,
                    y,
                    -eps
                ])
                    cylinder(
                        d=screw_hole_d,
                        h=lid_thickness+2*eps,
                        $fn=48
                    );
    }
}


// ==========================================
// DISPLAY LID
// ==========================================

lid();