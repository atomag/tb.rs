import sympy as sp
from sympy import exp, sqrt, pi, oo, Rational, simplify, symbols, integrate, diff


def generate_overlap_test_case(a_val=0.5, b_val=0.5, xA_val=0.0, xB_val=1.0):
    """Generate numerical test case for overlap integral."""
    a, b, x, xA, xB = symbols('a b x xA xB', real=True, positive=True)

    G_A = (2*a/pi)**(Rational(1,4)) * exp(-a*(x-xA)**2)
    G_B = (2*b/pi)**(Rational(1,4)) * exp(-b*(x-xB)**2)

    S = integrate(G_A * G_B, (x, -oo, oo))
    S_func = sp.lambdify((a, b, xA, xB), S)

    value = S_func(a_val, b_val, xA_val, xB_val)
    expected = (pi/(a_val + b_val))**0.5 * exp(-a_val*b_val/(a_val + b_val) * (xA_val - xB_val)**2)

    assert abs(value - expected) < 1e-10, "Overlap test case failed"

    return {
        'a': a_val,
        'b': b_val,
        'xA': xA_val,
        'xB': xB_val,
        'value': float(value)
    }


def generate_kinetic_test_case(a_val=0.5, b_val=0.5, xA_val=0.0, xB_val=1.0):
    """Generate numerical test case for kinetic energy integral."""
    a, b, x, xA, xB = symbols('a b x xA xB', real=True, positive=True)

    G_A = (2*a/pi)**(Rational(1,4)) * exp(-a*(x-xA)**2)
    G_B = (2*b/pi)**(Rational(1,4)) * exp(-b*(x-xB)**2)

    T_operator = -Rational(1,2) * diff(diff(G_B, x), x)
    T = integrate(G_A * T_operator, (x, -oo, oo))

    T_func = sp.lambdify((a, b, xA, xB), T)
    return {
        'a': a_val,
        'b': b_val,
        'xA': xA_val,
        'xB': xB_val,
        'value': float(T_func(a_val, b_val, xA_val, xB_val))
    }


def generate_rust_test_code():
    """Generate Rust test code from SymPy calculations."""
    # Overlap test cases
    overlap_cases = [
        generate_overlap_test_case(0.5, 0.5, 0.0, 0.0),
        generate_overlap_test_case(0.5, 0.5, 0.0, 1.0),
        generate_overlap_test_case(1.0, 0.5, 0.0, 0.5),
        generate_overlap_test_case(2.0, 1.0, 0.0, 2.0)
    ]

    # Kinetic energy test cases
    kinetic_cases = [
        generate_kinetic_test_case(0.5, 0.5, 0.0, 0.0),
        generate_kinetic_test_case(0.5, 0.5, 0.0, 1.0),
        generate_kinetic_test_case(1.0, 0.5, 0.0, 0.5),
        generate_kinetic_test_case(2.0, 1.0, 0.0, 2.0)
    ]

    # Generate Rust test code
    rust_code = """
#[cfg(test)]
mod tests {
    use crate::gaussian::overlap::*;
    use crate::gaussian::kinetic::*;
    use std::f64::consts::PI;

    /// Test overlap integrals calculated by SymPy
    #[test]
    fn test_overlap_integrals() {
        let test_cases = vec!{
"""

    for case in overlap_cases:
        rust_code += f"""
            (
                {case['a']},
                {case['b']},
                {case['xA']},
                {case['xB']},
                {case['value']},
            ),"""

    rust_code += """
        };

        for (a, b, xa, xb, expected) in test_cases {
            let result = overlap(a, b, xa, xb);
            assert!((result - expected).abs() < 1e-8,
                "Overlap failed: a={}, b={}, xa={}, xb={} - expected {}, got {}",
                a, b, xa, xb, expected, result
            );
        }
    }

    /// Test kinetic energy integrals calculated by SymPy
    #[test]
    fn test_kinetic_integrals() {
        let test_cases = vec!{
"""

    for case in kinetic_cases:
        rust_code += f"""
            (
                {case['a']},
                {case['b']},
                {case['xA']},
                {case['xB']},
                {case['value']},
            ),"""

    rust_code += """
        };

        for (a, b, xa, xb, expected) in test_cases {
            let result = kinetic(a, b, xa, xb);
            assert!((result - expected).abs() < 1e-8,
                "Kinetic failed: a={}, b={}, xa={}, xb={} - expected {}, got {}",
                a, b, xa, xb, expected, result
            );
        }
    }
}
"""

    return rust_code


def generate_gaussian_product_test_code():
    """Generate test code for Gaussian product theorem."""
    rust_code = """
    /// Test Gaussian product theorem
    #[test]
    fn test_gaussian_product_theorem() {
        use std::f64::consts::PI;

        // Test parameters
        let a = 0.5;
        let b = 0.5;
        let xa = 0.0;
        let xb = 1.0;
        let x = 0.5;

        // Calculate product of Gaussians
        let ga = (2.0 * a / PI).powf(0.25) * (-a * (x - xa).powi(2)).exp();
        let gb = (2.0 * b / PI).powf(0.25) * (-b * (x - xb).powi(2)).exp();
        let product = ga * gb;

        // Calculate expected K * G(p, xp)
        let p = a + b;
        let xp = (a * xa + b * xb) / p;
        let k = (-a * b / p * (xa - xb).powi(2)).exp();
        let gp = (2.0 * p / PI).powf(0.25) * (-p * (x - xp).powi(2)).exp();
        let expected = k * gp;

        assert!((product - expected).abs() < 1e-8,
            "Product theorem failed: expected {}, got {}",
            expected, product
        );
    }
"""

    return rust_code


def write_rust_test_file():
    """Write the generated Rust test code to a file."""
    test_code = generate_rust_test_code()

    # Check if we should include Gaussian product test
    if True:
        product_test = generate_gaussian_product_test_code()
        test_code = test_code.replace("    /// Test kinetic energy integrals calculated by SymPy",
                                    product_test + "\n    /// Test kinetic energy integrals calculated by SymPy")

    with open("/Users/boyu/code/ctb.rs/scripts/quantum_integral_tests.rs", "w") as f:
        f.write(test_code)

    print("✓ Generated Rust test code: /Users/boyu/code/ctb.rs/scripts/quantum_integral_tests.rs")


def verify_all_test_cases():
    """Verify all test cases before generating code."""
    print("Verifying test cases...")

    overlap_cases = [
        (0.5, 0.5, 0.0, 0.0),
        (0.5, 0.5, 0.0, 1.0),
        (1.0, 0.5, 0.0, 0.5),
        (2.0, 1.0, 0.0, 2.0)
    ]

    kinetic_cases = [
        (0.5, 0.5, 0.0, 0.0),
        (0.5, 0.5, 0.0, 1.0),
        (1.0, 0.5, 0.0, 0.5),
        (2.0, 1.0, 0.0, 2.0)
    ]

    all_pass = True

    for a, b, xa, xb in overlap_cases:
        try:
            case = generate_overlap_test_case(a, b, xa, xb)
            print(f"✓ Overlap [{a}, {b}, {xa}, {xb}]: {case['value']:.6g}")
        except Exception as e:
            print(f"✗ Overlap [{a}, {b}, {xa}, {xb}]: {e}")
            all_pass = False

    for a, b, xa, xb in kinetic_cases:
        try:
            case = generate_kinetic_test_case(a, b, xa, xb)
            print(f"✓ Kinetic [{a}, {b}, {xa}, {xb}]: {case['value']:.6g}")
        except Exception as e:
            print(f"✗ Kinetic [{a}, {b}, {xa}, {xb}]: {e}")
            all_pass = False

    if all_pass:
        print("\nAll test cases passed successfully!")
    else:
        raise Exception("Some test cases failed!")


def main():
    """Generate Rust test code from SymPy calculations."""
    print("Generating Quantum Chemistry Integral Tests")
    print("="*60)

    try:
        verify_all_test_cases()
        write_rust_test_file()

        print("\n" + "="*60)
        print("Rust test code generation complete!")
        print("="*60)

        print("\nGenerated test code is suitable for integration into your Rust project")

    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        print(traceback.format_exc())


if __name__ == "__main__":
    main()
