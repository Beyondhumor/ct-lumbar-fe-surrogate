"""Create an Abaqus deck with compressed fiber trusses removed."""

import argparse
import json
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True)
    parser.add_argument("--pass-number", type=int, required=True)
    args = parser.parse_args()
    root = os.path.dirname(os.path.abspath(__file__))
    folder = os.path.join(root, "nonlinear", args.case)
    result_path = os.path.join(folder, "nonlinear_result.json")
    with open(os.path.join(folder, "build.json"), "r") as stream:
        build = json.load(stream)
    if args.pass_number == 1:
        source_name = (
            "model.inp"
            if build.get("mesh_order", "quadratic") == "quadratic"
            else "model_coarse.inp"
        )
    else:
        source_name = "model_pass%d.inp" % args.pass_number
    output_name = "model_pass%d.inp" % (args.pass_number + 1)
    with open(result_path, "r") as stream:
        result = json.load(stream)
    removed = set(int(value) for value in result["compressed_fiber_elements"])
    with open(os.path.join(folder, source_name), "r") as stream:
        lines = stream.read().splitlines()
    output = []
    in_fibers = False
    removed_count = 0
    for line in lines:
        stripped = line.strip().upper()
        if stripped.startswith("*"):
            in_fibers = (
                stripped.startswith("*ELEMENT,")
                and "ELSET=FIBERS" in stripped
            )
        if in_fibers and line and not line.startswith("*"):
            element = int(line.split(",")[0])
            if element in removed:
                removed_count += 1
                continue
        output.append(line)
    if removed_count != len(removed):
        raise RuntimeError(
            "Removed %d elements but %d were requested"
            % (removed_count, len(removed))
        )
    with open(os.path.join(folder, output_name), "w") as stream:
        stream.write("\n".join(output) + "\n")
    print(folder, output_name, "removed", removed_count)


if __name__ == "__main__":
    main()
