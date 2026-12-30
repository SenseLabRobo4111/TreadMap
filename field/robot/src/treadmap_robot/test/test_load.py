"""The lines of tegrastats and nvidia-smi are read right."""

from treadmap_robot.load_node import Processor, computer, read_smi, read_tegrastats

LINE = (
    "12-30-2026 10:00:00 RAM 15321/62841MB (lfb 4x4MB) SWAP 0/31420MB (cached 0MB) CPU [10%@2201,20%@2201,off,30%@729] "
    "EMC_FREQ 40%@3199 GR3D_FREQ 87%@[1300,1300] NVENC off cpu@55.1C soc2@51C gpu@58.5C tj@59.1C "
    "VDD_GPU_SOC 24800mW/20100mW VDD_CPU_CV 4200mW/4100mW VIN_SYS_5V0 7000mW/6900mW"
)


def test_a_line_of_tegrastats():
    values = read_tegrastats(LINE)
    assert values == dict(gpu=87.0, memory=15321.0, memory_all=62841.0, power=29.0, gpu_temperature=58.5, cpu=20.0)


def test_a_line_without_anything_known():
    assert set(read_tegrastats("hello").values()) == {None}


def test_a_line_of_nvidia_smi():
    values = read_smi("98, 9123, 24564, 312.45, 71")
    assert values == dict(gpu=98.0, memory=9123.0, memory_all=24564.0, power=312.45, gpu_temperature=71.0)
    assert read_smi("98, 9123, 24564, [N/A], 71")["power"] is None


def test_processor_and_computer():
    ask = Processor()
    ask()
    assert 0 <= ask() <= 100
    assert computer()["cores"] >= 1
