"""Stable classifier IDs in the order used by the LIBERO task configs."""
import re

# Use full filenames for compatibility with BAKU, preserve the short-name
# lookup for existing selector datasets. The previously missing class is 0.
LIBERO_10_FULL = {
    'KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it': 0,
    'KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it': 1,
    'KITCHEN_SCENE8_put_both_moka_pots_on_the_stove': 2,
    'KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it': 3,
    'LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket': 4,
    'LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket': 5,
    'LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate': 6,
    'LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate': 7,
    'LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket': 8,
    'STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy': 9,
}
SHORT_TO_FULL = {re.sub(r"^.+_SCENE[0-9]+_", "", name): name for name in LIBERO_10_FULL}
LIBERO_10 = {short: LIBERO_10_FULL[full] for short, full in SHORT_TO_FULL.items()}

LIBERO_GOAL= {
    'open_the_middle_drawer_of_the_cabinet':0,
    'put_the_bowl_on_the_stove':1,
    'put_the_wine_bottle_on_top_of_the_cabinet':2,
    'open_the_top_drawer_and_put_the_bowl_inside':3,
    'put_the_bowl_on_top_of_the_cabinet':4,
    'turn_on_the_stove':5,
    'push_the_plate_to_the_front_of_the_stove':6,
    'put_the_cream_cheese_in_the_bowl':7,
    'put_the_bowl_on_the_plate':8,
    'put_the_wine_bottle_on_the_rack':9
}

LIBERO_SPATIAL= {
    'pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate':0,
    'pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate':1,
    'pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate':2,
    'pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate':3,
    'pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate':4,
    'pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate':5,
    'pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate':6,
    'pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate':7,
    'pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate':8,
    'pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate':9
}

LIBERO_OBJECT= {
    'pick_up_the_alphabet_soup_and_place_it_in_the_basket':0,
    'pick_up_the_ketchup_and_place_it_in_the_basket':1,
    'pick_up_the_bbq_sauce_and_place_it_in_the_basket':2,
    'pick_up_the_milk_and_place_it_in_the_basket':3,
    'pick_up_the_butter_and_place_it_in_the_basket':4,
    'pick_up_the_orange_juice_and_place_it_in_the_basket':5,
    'pick_up_the_chocolate_pudding_and_place_it_in_the_basket':6,
    'pick_up_the_salad_dressing_and_place_it_in_the_basket':7,
    'pick_up_the_cream_cheese_and_place_it_in_the_basket':8,
    'pick_up_the_tomato_sauce_and_place_it_in_the_basket':9
}

TASK_MAP = {
    'libero_10': LIBERO_10_FULL,
    'libero_object': LIBERO_OBJECT,
    'libero_spatial': LIBERO_SPATIAL,
    'libero_goal': LIBERO_GOAL,
}
