import os
root_dir = os.path.dirname(os.path.abspath(__file__))



def get_file(root_path):
    file_list = os.listdir(path=root_path)
    file_list = [os.path.join(root_path, f) for f in file_list]
    assert len(file_list) == 1, 'There are {} files in [{}]'.format(len(file_list), root_path)  #
    return file_list[0]

'''
CWRU
'''

# NC
NC = get_file(os.path.join(root_dir, r'Data/CWRU/NC'))
# IF
IF = get_file(os.path.join(root_dir, r'Data/CWRU/IF'))
# OF
OF = get_file(os.path.join(root_dir, r'Data/CWRU/OF'))
# RoF
RoF = get_file(os.path.join(root_dir, r'Data/CWRU/RoF'))
T_CWRU = [NC, IF, OF, RoF]


'''
SWJTU
'''
# NC
NC_SW = get_file(os.path.join(root_dir, r'Data/SWJTU/NC'))
# IF
IF_SW = get_file(os.path.join(root_dir, r'Data/SWJTU/IF'))
# OF
OF_SW = get_file(os.path.join(root_dir, r'Data/SWJTU/OF'))
# BALL
BALL_SW = get_file(os.path.join(root_dir, r'Data/SWJTU/RoF'))
T_SWJTU = [NC_SW, IF_SW, OF_SW, BALL_SW]
