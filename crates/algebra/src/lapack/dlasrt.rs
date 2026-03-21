use crate::{Error, Real, Result};

use super::support::{lsame, xerbla};

const SELECT: usize = 20;

#[allow(dead_code)]
pub(crate) fn dlasrt(id: char, d: &mut [Real]) -> Result<()> {
    let n = d.len();
    let dir = if lsame(id, 'D') {
        0
    } else if lsame(id, 'I') {
        1
    } else {
        return Err(xerbla("DLASRT", 1));
    };
    if n <= 1 {
        return Ok(());
    }

    let mut stack = [(0usize, 0usize); 32];
    let mut stkpnt = 1usize;
    stack[0] = (0, n - 1);

    while stkpnt > 0 {
        let (start, endd) = stack[stkpnt - 1];
        stkpnt -= 1;
        if endd <= start {
            continue;
        }
        if endd - start <= SELECT {
            if dir == 0 {
                for i in (start + 1)..=endd {
                    for j in (start + 1..=i).rev() {
                        if d[j] > d[j - 1] {
                            d.swap(j, j - 1);
                        } else {
                            break;
                        }
                    }
                }
            } else {
                for i in (start + 1)..=endd {
                    for j in (start + 1..=i).rev() {
                        if d[j] < d[j - 1] {
                            d.swap(j, j - 1);
                        } else {
                            break;
                        }
                    }
                }
            }
            continue;
        }

        let d1 = d[start];
        let d2 = d[endd];
        let i = (start + endd) / 2;
        let d3 = d[i];
        let dmnmx = if d1 < d2 {
            if d3 < d1 {
                d1
            } else if d3 < d2 {
                d3
            } else {
                d2
            }
        } else if d3 < d2 {
            d2
        } else if d3 < d1 {
            d3
        } else {
            d1
        };

        let mut i = start as isize - 1;
        let mut j = endd as isize + 1;
        loop {
            if dir == 0 {
                loop {
                    j -= 1;
                    if d[j as usize] >= dmnmx {
                        break;
                    }
                }
                loop {
                    i += 1;
                    if d[i as usize] <= dmnmx {
                        break;
                    }
                }
            } else {
                loop {
                    j -= 1;
                    if d[j as usize] <= dmnmx {
                        break;
                    }
                }
                loop {
                    i += 1;
                    if d[i as usize] >= dmnmx {
                        break;
                    }
                }
            }
            if i < j {
                d.swap(i as usize, j as usize);
            } else {
                break;
            }
        }

        let split = j as usize;
        let left = (start, split);
        let right = (split + 1, endd);
        let left_len = left.1.saturating_sub(left.0);
        let right_len = right.1.saturating_sub(right.0);
        let (first, second) = if left_len > right_len {
            (left, right)
        } else {
            (right, left)
        };
        if stkpnt + 2 > stack.len() {
            return Err(Error::Numerical(
                "DLASRT: explicit stack overflow".to_string(),
            ));
        }
        stack[stkpnt] = first;
        stkpnt += 1;
        stack[stkpnt] = second;
        stkpnt += 1;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dlasrt_sorts_increasing() {
        let mut values = [3.0, -1.0, 2.0, 5.0, 0.5];
        dlasrt('I', &mut values).unwrap();
        assert_eq!(values, [-1.0, 0.5, 2.0, 3.0, 5.0]);
    }

    #[test]
    fn test_dlasrt_sorts_decreasing() {
        let mut values = [3.0, -1.0, 2.0, 5.0, 0.5];
        dlasrt('D', &mut values).unwrap();
        assert_eq!(values, [5.0, 3.0, 2.0, 0.5, -1.0]);
    }

    #[test]
    fn test_dlasrt_rejects_invalid_id() {
        let mut values = [1.0, 2.0];
        assert!(dlasrt('X', &mut values).is_err());
    }

    #[test]
    fn test_dlasrt_handles_large_partition_without_overflow() {
        let mut values = [
            4.0, -2.0, 9.0, 1.5, 7.0, -8.0, 3.0, 2.5, 11.0, -1.0, 6.0, 0.0, 8.0, -5.0, 10.0, -3.5,
            5.5, 12.0, -4.0, 13.0, -6.0, 14.0, 15.0, -7.0,
        ];
        dlasrt('I', &mut values).unwrap();
        assert!(values.windows(2).all(|pair| pair[0] <= pair[1]));
    }
}
