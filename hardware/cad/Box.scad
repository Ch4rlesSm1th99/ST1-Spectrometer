// ==========================================
// OPTICAL ENCLOSURE - BOX
// Revision 8
// Retracted optical divider for screw clearance
// External-loading M3 captive nut pillars
// Reduced side wall cable openings
// All dimensions in mm
// ==========================================

module box() {

    // ======================================
    // ENCLOSURE PARAMETERS
    // ======================================

    wall = 3;
    floor = 4;

    inner_width = 108;
    inner_length = 140;
    inner_height = 33.4;


    // ======================================
    // CUVETTE LOCATING RECESS
    // ======================================

    holder_base = 36;
    recess_clearance = 0.3;
    recess_depth = 2;

    recess_side =
        holder_base + 2*recess_clearance;

    seat_z = floor - recess_depth;


    // ======================================
    // OPTICAL ASSEMBLY DIMENSIONS
    // ======================================

    baffle_end = 28 + 39.78;
    led_clearance = 15;

    xmin = -baffle_end - led_clearance;
    xmax = xmin + inner_width;

    ymax = baffle_end + led_clearance;
    ymin = ymax - inner_length;

    top = floor + inner_height;


    // ======================================
    // OPTICAL DIVIDER PARAMETERS
    // ======================================

    divider_thickness = 3;

    // Original divider start was 19 mm.
    // Retracted to clear physical baffle screws.
    divider_start = 24;


    // ======================================
    // BAFFLE SUPPORT PARAMETERS
    // ======================================

    support_distance = 48;
    support_length = 12;
    support_width = 10;
    support_gap = 0.2;

    optical_centre_height = 25.05;
    baffle_radius = 14.5;

    support_top =
        seat_z
        + optical_centre_height
        - baffle_radius
        - support_gap;


    // ======================================
    // M3 FASTENING PARAMETERS
    // ======================================

    pillar_size = 12;

    screw_hole_d = 3.5;
    screw_hole_depth = 11.5;

    // Measured nut dimensions:
    // Across flats: 5.45 mm
    // Across corners: 6.03 mm
    // Thickness: 2.30 mm

    nut_slot_width = 5.75;
    nut_slot_height = 2.7;

    nut_roof = 3;

    nut_channel_length =
        pillar_size/2 + wall + 1;


    // ======================================
    // SIDE WALL CABLE EXIT PARAMETERS
    // ======================================

    show_cable_exits = true;

    // Reduced LED cable openings
    led_exit_width = 5;
    led_exit_height = 4;

    // Reduced sensor cable opening
    sensor_exit_width = 8;
    sensor_exit_height = 4;

    // Height above internal floor
    cable_floor_clearance = 0.5;

    cable_exit_z =
        floor + cable_floor_clearance;

    // Boolean operation tolerance
    eps = 0.02;


    // ======================================
    // BOX GEOMETRY
    // ======================================

    difference() {

        union() {

            // ==============================
            // OUTER SHELL
            // ==============================

            difference() {

                // Outer solid box
                translate([
                    xmin - wall,
                    ymin - wall,
                    0
                ])
                    cube([
                        inner_width + 2*wall,
                        inner_length + 2*wall,
                        top
                    ]);

                // Hollow internal cavity
                translate([
                    xmin,
                    ymin,
                    floor
                ])
                    cube([
                        inner_width,
                        inner_length,
                        inner_height + eps
                    ]);

                // Cuvette locating recess
                translate([
                    -recess_side/2,
                    -recess_side/2,
                    seat_z
                ])
                    cube([
                        recess_side,
                        recess_side,
                        recess_depth + eps
                    ]);
            }


            // ==============================
            // 45 DEGREE OPTICAL DIVIDER
            // Retracted for hardware clearance
            // ==============================

            translate([
                -divider_start,
                divider_start,
                floor - eps
            ])
                rotate([0, 0, 135])

                    translate([
                        0,
                        -divider_thickness/2,
                        0
                    ])
                        cube([
                            (ymax-divider_start)
                                *sqrt(2),

                            divider_thickness,
                            inner_height + eps
                        ]);


            // ==============================
            // INDEPENDENT BAFFLE SUPPORTS
            // ==============================

            for (angle = [180, 90]) {

                rotate([0, 0, angle])

                    translate([
                        support_distance
                            - support_length/2,

                        -support_width/2,
                        floor - eps
                    ])
                        cube([
                            support_length,
                            support_width,
                            support_top-floor+eps
                        ]);
            }


            // ==============================
            // FOUR CORNER PILLARS
            // ==============================

            for (x = [
                xmin,
                xmax-pillar_size
            ])

                for (y = [
                    ymin,
                    ymax-pillar_size
                ])

                    translate([
                        x-eps,
                        y-eps,
                        floor-eps
                    ])
                        cube([
                            pillar_size+2*eps,
                            pillar_size+2*eps,
                            inner_height+eps
                        ]);
        }


        // ==================================
        // SCREW HOLES AND EXTERNAL NUT SLOTS
        // ==================================

        for (side = [0, 1])

            for (y = [
                ymin+pillar_size/2,
                ymax-pillar_size/2
            ]) {

                x = side == 0
                    ? xmin+pillar_size/2
                    : xmax-pillar_size/2;


                // Vertical blind screw hole
                translate([
                    x,
                    y,
                    top-screw_hole_depth
                ])
                    cylinder(
                        d=screw_hole_d,
                        h=screw_hole_depth+eps,
                        $fn=48
                    );


                // External captive nut slot
                translate([
                    x,
                    y,
                    top-nut_roof-nut_slot_height
                ])

                    rotate([
                        0,
                        0,
                        (1-side)*180
                    ]) {

                        // Hexagonal nut pocket
                        cylinder(
                            r=nut_slot_width/sqrt(3),
                            h=nut_slot_height,
                            $fn=6
                        );

                        // External insertion channel
                        translate([
                            0,
                            -nut_slot_width/2,
                            0
                        ])
                            cube([
                                nut_channel_length,
                                nut_slot_width,
                                nut_slot_height
                            ]);
                    }
            }


        // ==================================
        // LOW-LEVEL SIDE WALL CABLE EXITS
        // ==================================

        if (show_cable_exits) {

            // ==============================
            // SCATTER LED EXIT
            // Negative X wall
            // ==============================

            translate([
                xmin - wall - eps,
                -led_exit_width/2,
                cable_exit_z
            ])
                cube([
                    wall + 2*eps,
                    led_exit_width,
                    led_exit_height
                ]);


            // ==============================
            // MAIN LED EXIT
            // Positive Y wall
            // ==============================

            translate([
                -led_exit_width/2,
                ymax - eps,
                cable_exit_z
            ])
                cube([
                    led_exit_width,
                    wall + 2*eps,
                    led_exit_height
                ]);


            // ==============================
            // AS7343 SENSOR EXIT
            // Negative Y wall
            // ==============================

            translate([
                -sensor_exit_width/2,
                ymin - wall - eps,
                cable_exit_z
            ])
                cube([
                    sensor_exit_width,
                    wall + 2*eps,
                    sensor_exit_height
                ]);
        }
    }
}


// ==========================================
// DISPLAY BOX
// ==========================================

box();