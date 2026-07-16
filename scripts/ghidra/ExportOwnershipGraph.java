// Export direct call/caller edges for exact released-binary function names.
//
// Usage:
//   -postScript ExportOwnershipGraph.java OUT_TSV FUNCTION [FUNCTION ...]

// @category gxtb.recovery

// This is deliberately a narrow graph exporter. It preserves exact Ghidra
// symbol names and addresses so later dynamic captures can distinguish a
// direct owner from an indirect interface dispatch or an outlined worker.

import ghidra.app.script.GhidraScript;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.FunctionIterator;
import ghidra.program.model.symbol.Symbol;
import ghidra.program.model.symbol.SymbolTable;

import java.io.File;
import java.io.FileWriter;
import java.io.PrintWriter;
import java.util.Arrays;
import java.util.List;
import java.util.Set;
import java.util.TreeSet;

public class ExportOwnershipGraph extends GhidraScript {
    @Override
    protected void run() throws Exception {
        String[] args = getScriptArgs();
        if (args.length < 2) {
            throw new IllegalArgumentException(
                "expected OUT_TSV followed by at least one exact function name"
            );
        }

        File output = new File(args[0]);
        File parent = output.getParentFile();
        if (parent != null && !parent.exists() && !parent.mkdirs()) {
            throw new RuntimeException("failed to create output directory: " + parent);
        }

        try (PrintWriter out = new PrintWriter(new FileWriter(output))) {
            out.println("target\ttarget_entry\tdirection\tpeer\tpeer_entry");
            for (String name : Arrays.copyOfRange(args, 1, args.length)) {
                Function target = resolveExact(name);
                if (target == null) {
                    out.printf("%s\t\tmissing\t\t%n", name);
                    println("missing target: " + name);
                    continue;
                }

                Set<Function> callers = new TreeSet<>((left, right) ->
                    left.getEntryPoint().compareTo(right.getEntryPoint())
                );
                callers.addAll(target.getCallingFunctions(monitor));
                for (Function caller : callers) {
                    writeEdge(out, target, "caller", caller);
                }

                Set<Function> callees = new TreeSet<>((left, right) ->
                    left.getEntryPoint().compareTo(right.getEntryPoint())
                );
                callees.addAll(target.getCalledFunctions(monitor));
                for (Function callee : callees) {
                    writeEdge(out, target, "callee", callee);
                }

                if (callers.isEmpty() && callees.isEmpty()) {
                    out.printf(
                        "%s\t%s\tnone\t\t%n",
                        target.getName(),
                        target.getEntryPoint()
                    );
                }
                println(
                    "exported ownership edges for " + target.getName()
                        + " callers=" + callers.size()
                        + " callees=" + callees.size()
                );
            }
        }
    }

    private void writeEdge(PrintWriter out, Function target, String direction, Function peer) {
        out.printf(
            "%s\t%s\t%s\t%s\t%s%n",
            target.getName(),
            target.getEntryPoint(),
            direction,
            peer.getName(),
            peer.getEntryPoint()
        );
    }

    private Function resolveExact(String name) {
        SymbolTable symbols = currentProgram.getSymbolTable();
        List<Symbol> matchingSymbols = symbols.getGlobalSymbols(name);
        if (matchingSymbols != null) {
            for (Symbol symbol : matchingSymbols) {
                Function function = getFunctionAt(symbol.getAddress());
                if (function == null) {
                    function = getFunctionContaining(symbol.getAddress());
                }
                if (function != null) {
                    return function;
                }
            }
        }

        FunctionIterator functions = currentProgram.getFunctionManager().getFunctions(true);
        while (functions.hasNext()) {
            Function function = functions.next();
            if (name.equals(function.getName())) {
                return function;
            }
        }
        return null;
    }
}
