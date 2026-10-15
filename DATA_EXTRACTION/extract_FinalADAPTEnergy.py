"""
Extract Final ADAPT-VQE energies from file
Output: 1 dòng duy nhất với format [val1, val2, val3, ...]
"""

import re
import sys
import os

def extract_final_energies(input_file):
    """Extract tất cả giá trị từ dòng "Final ADAPT-VQE energy:" """
    
    with open(input_file, 'r') as f:
        content = f.read()
    
    # Pattern: "Final ADAPT-VQE energy: <number>"
    pattern = r"Final ADAPT-VQE energy:\s+([-\d.]+)"
    matches = re.findall(pattern, content)
    
    # Convert to float
    energies = []
    for match in matches:
        try:
            energy = float(match)
            energies.append(energy)
        except ValueError:
            print(f"⚠️  Warning: Could not convert '{match}' to float")
    
    return energies

def main():
    if len(sys.argv) < 2:
        print("Usage: python extract_final_energies_list.py <input_file> [output_file]")
        print("\nExample:")
        print("  python extract_final_energies_list.py result.txt energies.txt")
        print("  python extract_final_energies_list.py result.txt  # Print to console")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else None
    
    # Check file exists
    if not os.path.exists(input_file):
        print(f"❌ File not found: {input_file}")
        sys.exit(1)
    
    print(f"{'='*80}")
    print(f"EXTRACT FINAL ADAPT-VQE ENERGIES (LIST FORMAT)")
    print(f"{'='*80}")
    print(f"Input file: {input_file}\n")
    
    # Extract energies
    print("Extracting energies...")
    energies = extract_final_energies(input_file)
    
    print(f"✓ Found {len(energies)} energies\n")
    
    if len(energies) == 0:
        print("❌ No energies found!")
        sys.exit(1)
    
    # Print statistics
    print(f"Statistics:")
    print(f"  Min energy: {min(energies):.12f}")
    print(f"  Max energy: {max(energies):.12f}")
    print(f"  Mean energy: {sum(energies)/len(energies):.12f}")
    
    # ← CHÍNH: Format dạng list [val1, val2, ...]
    list_str = str(energies)
    
    print(f"\nEnergies list (1 dòng):")
    print(list_str)
    
    # Write to file if specified
    if output_file:
        with open(output_file, 'w') as f:
            f.write(list_str)
        
        print(f"\n✓ Written to: {output_file}")
    
    print(f"{'='*80}")
    print("Done!")

if __name__ == "__main__":
    main()