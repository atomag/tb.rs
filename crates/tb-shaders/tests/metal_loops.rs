#[path = "../metal.rs"]
mod metal;

use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{Block, Expression, Span, Statement};

#[test]
fn metal_phi_copies_use_body_snapshots_on_each_continue_path() {
    const DEPTH: usize = 10;
    for early in [false, true] {
        let span = Span::UNDEFINED;
        let mut module = naga::Module::default();
        let ty = module.types.insert(
            naga::Type { name: None, inner: naga::TypeInner::Scalar(naga::Scalar::BOOL) },
            span,
        );
        let mut function = naga::Function::default();
        let [a, b] = ["a", "b"].map(|name| {
            let local = function.local_variables.append(
                naga::LocalVariable { name: Some(name.into()), ty, init: None },
                span,
            );
            function.expressions.append(Expression::LocalVariable(local), span)
        });
        let expressions = &mut function.expressions;
        let old_a = expressions.append(Expression::Load { pointer: a }, span);
        let old_b = expressions.append(Expression::Load { pointer: b }, span);
        // Each operation doubles the number of inputs if the writer loses
        // the temporary. The value remains equal to the original a.
        let mut copy = old_a;
        for _ in 0..DEPTH {
            copy = expressions.append(
                Expression::Binary { op: naga::BinaryOperator::LogicalOr, left: copy, right: copy },
                span,
            );
        }
        let mut body = Block::new();
        body.push(Statement::Emit(naga::Range::new_from_bounds(old_a, copy)), span);
        if early {
            body.push(
                Statement::If {
                    condition: old_b,
                    accept: Block::from_vec(vec![Statement::Continue]),
                    reject: Block::new(),
                },
                span,
            );
            body.push(
                Statement::If {
                    condition: old_a,
                    accept: Block::from_vec(vec![Statement::Break]),
                    reject: Block::new(),
                },
                span,
            );
        }
        body.push(Statement::Continue, span);
        let done = expressions.append(Expression::Load { pointer: b }, span);
        let continuing = Block::from_vec(vec![
            Statement::Store { pointer: a, value: old_b },
            Statement::Store { pointer: b, value: copy },
            Statement::Emit(naga::Range::new_from_bounds(done, done)),
        ]);
        function.body.push(Statement::Loop { body, continuing, break_if: Some(done) }, span);
        let handle = module.functions.append(function, span);
        let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
        validator.validate(&module).unwrap();
        metal::normalize_metal_loops(&mut module);
        let info = validator.validate(&module).unwrap();
        let Statement::Loop { body, continuing, break_if } = &module.functions[handle].body[0] else {
            panic!("missing loop");
        };
        assert!(continuing.is_empty() && break_if.is_none());
        let [
            prefix @ ..,
            Statement::Store { pointer: x, value: y },
            Statement::Store { pointer: z, value: w },
            Statement::Emit(load),
            Statement::If { condition, accept, reject },
        ] = &body[..] else {
            panic!("the copies must precede the break test");
        };
        assert_eq!((*x, *y, *z, *w), (a, old_b, b, copy));
        assert_eq!(load.first_and_last(), Some((done, done)));
        assert_eq!(*condition, done);
        assert!(matches!(&accept[..], [Statement::Break]) && reject.is_empty());
        if early {
            let [
                Statement::Store { pointer: flag, value: clear },
                Statement::Emit(_),
                Statement::If { condition: request, accept: skip, .. },
                Statement::Emit(_),
                Statement::If { condition: guard, accept, reject },
            ] = prefix else {
                panic!("the early continue must skip only the rest of the body");
            };
            let expressions = &module.functions[handle].expressions;
            assert!(matches!(expressions[*clear], Expression::Literal(naga::Literal::Bool(false))));
            assert_eq!(*request, old_b);
            let [Statement::Store { pointer, value }] = &skip[..] else {
                panic!("missing continue flag");
            };
            assert_eq!(pointer, flag);
            assert!(matches!(expressions[*value], Expression::Literal(naga::Literal::Bool(true))));
            assert!(matches!(expressions[*guard], Expression::Load { pointer } if pointer == *flag));
            assert!(accept.is_empty());
            assert!(matches!(&reject[..], [Statement::If { condition, .. }] if *condition == old_a));
        } else {
            assert!(matches!(prefix, [Statement::Emit(_)]));
        }
        let (msl, _) =
            naga::back::msl::write_string(&module, &info, &Default::default(), &Default::default())
                .unwrap();
        assert_eq!(msl.matches(" || ").count(), DEPTH);
    }
}
